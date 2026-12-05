"""Paired axis/norm histories and low-rank models on shared mechanical support."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from data import CONFIG, DT, WINDOWS, rounds_split, windows
from regression import regress, scores
import joint


def design(cube, history):
    step = CONFIG['lag_step_ms']
    indices = np.arange(0, history + 1, step) // round(DT * 1000)
    return cube[:, indices].reshape(len(cube), -1)


def stack(trials, streams):
    values, labels, targets = [], [], []
    for tr in trials:
        start, end = tr.start, tr.start + tr.duration
        time = np.arange(start + max(WINDOWS) / 1000 + DT, end, DT)
        values.append(windows(streams, time, start, signed_history=True))
        targets.append(np.stack([np.interp(time-start, np.linspace(0, tr.duration, 101), c)
                                 for c in tr.curves], axis=1))
        labels.append(pd.DataFrame(dict(fold=tr.round, direction=tr.direction,
                                        pc_s=time, start_pc_s=start, end_pc_s=end)))
    return ({name: tuple(np.concatenate([v[name][i] for v in values]) for i in range(3))
             for name in values[0]}, pd.concat(labels, ignore_index=True), np.concatenate(targets))


def run(trials, streams, out, ridge_only=False):
    features, index, y = stack(trials, streams)
    rounds = index.fold.to_numpy()
    motion = 'imu' in features
    modalities = ['force', 'imu', 'fusion'] if motion else ['force']
    common = features[modalities[-1]][2]
    index.assign(**{name: features[name][2] for name in modalities}, common=common).to_csv(
        out / 'coverage.csv.gz', index=False)
    tuning, optimization, selected, records = [], [], [], []
    for mod in modalities:
        raw, norm, own = features[mod]
        axis = features[mod + '_axis'][1] if mod != 'force' else norm
        norm_x = {h: design(norm, h) for h in [0, *WINDOWS]}
        axis_x = {h: design(axis, h) for h in [0, *WINDOWS]}
        difference = np.hstack([norm[:, 0], (norm[:, 0] - norm[:, 1]) / DT])
        scopes = [('common', common)]
        if not np.array_equal(common, own):
            scopes.append(('own', own))
        for scope, mask in scopes:
            print(f'  {mod}/{scope}: {mask.sum()}/{len(index)} points', flush=True)
            for fold, train, test, inner in rounds_split(rounds):
                train, test = train & mask, test & mask
                if not train.any() or not test.any():
                    continue

                def fit(x, h, alpha, rank, kind, a, b, validation):
                    if kind != 'joint':
                        return regress(x, y, rounds, a, b, alpha, rank)
                    pred, mean, sd, log = joint.predict(x, y, rounds, a, b, rank, alpha, CONFIG['joint'])
                    optimization.extend(dict(scope=scope, modality=mod, fold=fold, validation=validation,
                                             window_ms=h, penalty=alpha, rank=rank, **row) for row in log)
                    return pred, mean, sd

                def tune(name, xs, candidates, kind='ridge'):
                    winners = {}
                    for h, alpha, rank in candidates:
                        errors = []
                        for val, a, b in inner:
                            a, b = a & mask, b & mask
                            err, n = np.nan, 0
                            if a.any() and b.any():
                                pred, _, scale = fit(xs[h], h, alpha, rank, kind, a, b, val)
                                squared = ((pred - y[b]) / scale)**2
                                n = int(np.isfinite(squared).sum())
                                if n:
                                    err = np.nanmean(squared)
                            tuning.append([scope, mod, fold, val, name, h, alpha, rank, err, n])
                            if n:
                                errors.append(err)
                        candidate = (np.mean(errors) if errors else np.inf, h, alpha, rank)
                        if h not in winners or candidate < winners[h]:
                            winners[h] = candidate
                    best = min(winners.values())
                    if not np.isfinite(best[0]):
                        raise ValueError(f'No interpretable inner scores for {mod}/{scope}/{fold}/{name}')
                    return best[1:], {h: result[1:] for h, result in winners.items()}

                def add(name, xs, parameters, kind='ridge'):
                    h, alpha, rank = parameters
                    x = xs[h]
                    pred, means, _ = fit(x, h, alpha, rank, kind, train, test, 'outer')
                    selected.append([scope, mod, fold, name, h, alpha, rank, x.shape[1], train.sum(), test.sum()])
                    ti, ci = np.where(np.isfinite(y[test]) & np.isfinite(pred))
                    frame = index.loc[test].iloc[ti].copy()
                    frame['channel'] = ci + 1
                    frame['true'] = y[test][ti, ci]
                    frame['pred'] = pred[ti, ci]
                    frame['mean_train'] = means[ci]
                    records.append(frame.assign(model=name, scope=scope, modality=mod))

                alphas = CONFIG['ridge_alphas']
                prefix = 'Force' if mod == 'force' else 'Axis'
                for name, xs in [(prefix, axis_x), *([('Norm', norm_x)] if mod != 'force' else [])]:
                    for support, durations in [('current', [0]), ('history', WINDOWS)]:
                        label = f'{name}-{support}'
                        choice, by_window = tune(label, xs, product(durations, alphas, [0]))
                        add(label, xs, choice)
                        if name == prefix and support == 'history':
                            axis_choices = by_window
                add('M0-archive-design', {0: raw}, (0, 10, 0))
                choice, _ = tune('Current+25ms-difference', {0: difference}, product([0], alphas, [0]))
                add('Current+25ms-difference', {0: difference}, choice)
                if not ridge_only:
                    legacy, _ = tune('M2-legacy', axis_x, product(WINDOWS, alphas, CONFIG['ranks']), 'legacy')
                    add('M2-legacy', axis_x, legacy, 'legacy')
                    best, _ = tune('M2-joint', axis_x, product(WINDOWS, CONFIG['joint']['penalties'], CONFIG['ranks']), 'joint')
                    add('M2-joint', axis_x, best, 'joint')
                    add('Ridge-joint-window', axis_x, axis_choices[best[0]])
    pd.DataFrame(tuning, columns=['scope', 'modality', 'fold', 'validation', 'model', 'window_ms',
                                  'regularization', 'rank', 'normalized_mse', 'n']).to_csv(out / 'inner.csv', index=False)
    pd.DataFrame(optimization).to_csv(out / 'optimization.csv', index=False)
    choices = pd.DataFrame(selected, columns=['scope', 'modality', 'fold', 'model', 'window_ms', 'regularization',
                                               'rank', 'features', 'train_points', 'test_points'])
    choices.to_csv(out / 'selection.csv', index=False)
    frame = pd.concat(records, ignore_index=True)
    frame['nonnegative'] = frame.pred.clip(lower=0)
    compare_keys = ['scope', 'modality', 'fold', 'direction', 'pc_s', 'channel']
    assert not frame.duplicated(compare_keys + ['model']).any()
    support = frame.groupby(compare_keys).model.nunique()
    expected = choices.groupby(['scope', 'modality', 'fold']).model.nunique()
    assert support.eq(expected.reindex(support.index.droplevel(['direction', 'pc_s', 'channel'])).to_numpy()).all()
    for _, g in frame.query("scope=='common' and model=='M0-archive-design'").groupby(['fold','direction','pc_s','channel']):
        assert len(g) == len(modalities)
    assert (frame.pc_s - frame.start_pc_s >= max(WINDOWS)/1000 - 1e-9).all()
    frame.to_csv(out / 'predictions.csv.gz', index=False, float_format='%.17g')
    summarize_predictions(out)
    print(f'  verified {len(frame)} prediction rows with paired model and modality support', flush=True)


def summarize_predictions(out):
    frame = pd.read_csv(out / 'predictions.csv.gz', float_precision='round_trip')
    assert np.array_equal(frame.nonnegative, np.maximum(0, frame.pred))
    keys = ['scope', 'modality', 'channel', 'model']
    for name, by in [('direction', keys + ['direction']), ('pooled', keys), ('fold', keys + ['direction', 'fold'])]:
        versions = [('raw', frame), ('nonnegative', frame.assign(pred=frame.nonnegative))]
        metric = pd.concat([scores(table, by).assign(output_version=label) for label, table in versions])
        negative = frame.assign(negative=frame.pred < 0).groupby(by).agg(
            negative_fraction=('negative','mean'), minimum_raw_mV=('pred','min')).reset_index()
        metric.merge(negative, on=by, validate='many_to_one').to_csv(out / f'metrics_{name}.csv', index=False)
