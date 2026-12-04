"""Leave-round-out mechanical prediction at physical timestamps."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CONFIG, DT, WINDOWS, rounds_split, windows


def scores(frame, keys):
    def measure(g):
        y, p = g.true, g.pred
        error = ((y - p) ** 2).sum()
        variance = ((y - y.mean()) ** 2).sum()
        baseline = ((y - g.mean_train) ** 2).sum()
        within = g[['true', 'pred']] - g.groupby(['fold', 'direction'])[['true', 'pred']].transform('mean')
        we = ((within.true - within.pred) ** 2).sum()
        wv = (within.true ** 2).sum()
        return pd.Series(dict(n=len(g), seconds=len(g) * DT, trials=g[['fold', 'direction']].drop_duplicates().shape[0],
                              folds=g.fold.nunique(), r2=1 - error / variance if variance > 1e-14 else np.nan,
                              rmse_mV=np.sqrt(error / len(g)), pearson=y.corr(p) if y.std() > 0 and p.std() > 0 else np.nan,
                              skill=1 - error / baseline if baseline > 1e-14 else np.nan,
                              within_r=within.true.corr(within.pred) if within.true.std() > 0 and within.pred.std() > 0 else np.nan,
                              within_r2=1 - we / wv if wv > 1e-14 else np.nan,
                              target_sd_mV=y.std(), within_target_sd_mV=within.true.std(),
                              flat_target=y.std() < 1e-5, flat_within=within.true.std() < 1e-5))
    columns = ['fold', 'direction', 'true', 'pred', 'mean_train']
    return frame.groupby(keys)[columns].apply(measure).reset_index()


def regress(x, y, rounds, tr, te, alpha, rank=0):
    assert not (tr & te).any()
    assert not set(rounds[tr]) & set(rounds[te])
    mu, scale = np.full(y.shape[1], np.nan), np.full(y.shape[1], np.nan)
    train_pred = np.full((tr.sum(), y.shape[1]), np.nan)
    pred = np.full((te.sum(), y.shape[1]), np.nan)
    for c in range(y.shape[1]):
        keep = tr & np.isfinite(y[:, c])
        if np.unique(rounds[keep]).size < 2:
            continue
        target = y[keep, c]
        mu[c], scale[c] = target.mean(), max(target.std(), 1e-8)
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(x[keep], (target - mu[c]) / scale[c])
        pred[:, c] = model.predict(x[te])
        if rank:
            train_pred[:, c] = model.predict(x[tr])
    if rank:
        active = np.isfinite(mu)
        if active.any():
            pca = PCA(n_components=min(rank, active.sum(), tr.sum()), svd_solver='full')
            pca.fit(train_pred[:, active])
            pred[:, active] = pca.inverse_transform(pca.transform(pred[:, active]))
    return pred * scale + mu, mu, scale


def choose(model, candidates, y, rounds, valid, inner, tuning, scope, modality, fold):
    losses = []
    for features, size, alpha, rank in candidates:
        loss = []
        for val, fit, test in inner:
            fit, test = fit & valid, test & valid
            error, n = np.nan, 0
            if fit.any() and test.any():
                p, _, scale = regress(features, y, rounds, fit, test, alpha, rank)
                squared = ((p - y[test]) / scale) ** 2
                n = np.isfinite(squared).sum()
                if n:
                    error = np.nanmean(squared)
            tuning.append([scope, modality, model, fold, val, size, alpha, rank, error, n])
            loss.append(error)
        finite = np.asarray(loss)[np.isfinite(loss)]
        losses.append(finite.mean() if len(finite) else np.inf)
    if not np.isfinite(losses).any():
        raise ValueError(f'No interpretable inner score for {scope}, {modality}, {model}, fold {fold}')
    return candidates[np.argmin(losses)]


def designs(raw, derived):
    # The matched instantaneous comparator includes the same backward rate.
    current = np.hstack([derived[:, 0], (derived[:, 0] - derived[:, 1]) / DT])
    fir = {}
    for duration in WINDOWS:
        lags = np.arange(CONFIG['lag_step_ms'], duration + 1, CONFIG['lag_step_ms'])
        indices = np.rint(lags / (DT * 1000)).astype(int)
        fir[duration] = np.hstack([current, derived[:, indices].reshape(len(raw), -1)])
    return current, fir


def verify_predictions(frame, coverage, modalities):
    keys = ['scope', 'modality', 'fold', 'direction', 'pc_s', 'channel']
    assert not frame.duplicated(keys + ['model']).any()
    assert frame.groupby(keys).model.nunique().eq(4).all()
    common = frame[frame.scope.eq('common') & frame.model.eq('M0')]
    assert common.groupby(keys[2:]).modality.nunique().eq(len(modalities)).all()
    assert not (coverage.pc_s < coverage.start_pc_s + max(WINDOWS) / 1000 - 1e-8).any()


def run(trials, sources, output):
    labels, all_targets, values = [], [], []
    for tr in trials:
        start, end = tr.start, tr.start + tr.duration
        time = np.arange(start + max(WINDOWS) / 1000 + DT, end, DT)
        targets = np.stack([np.interp(time - start, np.linspace(0, tr.duration, 101), curve)
                            for curve in tr.curves], axis=1)
        values.append(windows(sources, time, start))
        labels.append(pd.DataFrame(dict(fold=tr.round, direction=tr.direction, pc_s=time,
                                        start_pc_s=start, end_pc_s=end)))
        all_targets.append(targets)
    index = pd.concat(labels, ignore_index=True)
    y = np.vstack(all_targets)
    rounds = index.fold.to_numpy()
    modalities = list(values[0])
    all_features = {mod: tuple(np.concatenate([group[mod][i] for group in values]) for i in range(3))
                    for mod in modalities}
    masks = {mod: feature[2] for mod, feature in all_features.items()}
    common = np.logical_and.reduce(list(masks.values()))
    coverage = index.assign(**masks, common=common)
    coverage.to_csv(output / 'regression_coverage.csv.gz', index=False)
    tuning, choices, records = [], [], []
    for mod, (raw, derived, own) in all_features.items():
        current, fir = designs(raw, derived)
        for scope, valid in [('common', common), ('own', own)]:
            print(f'  {mod}/{scope}: {valid.sum()}/{len(index)} points', flush=True)
            for fold, train, test, inner in rounds_split(rounds):
                tr, te = valid & train, valid & test
                if not te.any() or not tr.any():
                    continue
                alphas = CONFIG['ridge_alphas']
                a0 = choose('instant_tuned', [(current, 0, a, 0) for a in alphas],
                            y, rounds, valid, inner, tuning, scope, mod, fold)
                m1 = choose('M1', [(fir[w], w, a, 0) for w, a in product(WINDOWS, alphas)],
                            y, rounds, valid, inner, tuning, scope, mod, fold)
                # Use the M1 window to isolate the rank/regularization comparison.
                m2 = choose('M2', [(fir[m1[1]], m1[1], a, r) for a, r in product(alphas, CONFIG['ranks'])],
                            y, rounds, valid, inner, tuning, scope, mod, fold)
                for model, (x, duration, alpha, rank) in [('M0', (raw, 0, 10, 0)), ('instant_tuned', a0), ('M1', m1), ('M2', m2)]:
                    z, means, _ = regress(x, y, rounds, tr, te, alpha, rank)
                    choices.append([scope, mod, fold, model, duration, alpha, rank, x.shape[1], tr.sum(), te.sum()])
                    time_idx, ch_idx = np.where(np.isfinite(y[te]) & np.isfinite(z))
                    frame = index.loc[te].iloc[time_idx].copy()
                    frame['channel'] = ch_idx + 1
                    frame['true'] = y[te][time_idx, ch_idx]
                    frame['pred'] = z[time_idx, ch_idx]
                    frame['mean_train'] = means[ch_idx]
                    records.append(frame.assign(model=model, scope=scope, modality=mod))
    frame = pd.concat(records, ignore_index=True)
    verify_predictions(frame, coverage, modalities)
    frame.to_csv(output / 'reg_predictions.csv.gz', index=False)
    keys = ['scope', 'model', 'modality', 'channel']
    scores(frame, keys + ['direction']).to_csv(output / 'reg_by_direction.csv', index=False)
    scores(frame, keys).to_csv(output / 'reg_pooled.csv', index=False)
    scores(frame, keys + ['direction', 'fold']).to_csv(output / 'reg_by_fold.csv', index=False)
    pd.DataFrame(tuning, columns=['scope', 'modality', 'model', 'fold', 'inner_validation', 'window_ms',
                                  'alpha', 'rank', 'normalized_mse', 'n']).to_csv(output / 'reg_inner_scores.csv', index=False)
    pd.DataFrame(choices, columns=['scope', 'modality', 'fold', 'model', 'window_ms', 'alpha', 'rank',
                                   'features', 'train_points', 'test_points']).to_csv(output / 'reg_selected.csv', index=False)
    return len(frame)
