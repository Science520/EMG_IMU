"""Trial-level EMG classification and paired onset sensitivity."""
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import CONFIG, DIRECTIONS, DT, rounds_split


def fit(x, y, train, test):
    assert not (train & test).any()
    assert np.unique(y[train]).size >= 2
    model = make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                          StandardScaler(),
                          LogisticRegression(C=CONFIG['logistic_c'], class_weight='balanced',
                                             random_state=CONFIG['seed']))
    x = x.reshape(len(y), -1)
    return model.fit(x[train], y[train]).predict(x[test])


def bilateral(x):
    left, right = x[:, :8], x[:, 8:]
    return np.concatenate((x, left + right, left - right,
                           (left - right) / (np.abs(left) + np.abs(right) + 1e-6)), axis=1)


def waveform_features(wave, grid, integral=None):
    if not np.isfinite(wave).all():
        return np.full(7, np.nan)
    return np.array([wave.mean(), np.trapezoid(wave, grid) if integral is None else integral,
                     wave.max(), grid[wave.argmax()],
                     *[part.mean() for part in np.array_split(wave, 3)]])


def diagnostics(f, repeat, selection):
    records = []
    for channel, g in f.groupby('channel'):
        a = g.pivot(index='trial', columns='direction', values='mean_mV').reindex(columns=DIRECTIONS)
        med = a.median()
        complete = a.dropna()
        left = repeat[(repeat.channel == channel) & repeat.direction.eq('left')]
        cv, shape = (left.iloc[0][['cv', 'shape_r']] if len(left) else (np.nan, np.nan))
        row = dict(channel=channel, muscle=g.muscle.iloc[0], left_cv=cv, left_shape_r=shape,
                   complete_rounds=len(complete),
                   left_wins=int((complete.left > complete[DIRECTIONS[1:]].max(axis=1)).sum()),
                   left_ratio=med.left / med[DIRECTIONS[1:]].max())
        for direction in DIRECTIONS:
            row[f'n_{direction}'] = a[direction].count()
            row[f'median_{direction}_mV'] = med[direction]
            if direction != 'left':
                row[f'left_minus_{direction}_mV'] = med.left - med[direction]
        old = selection[selection.channel.eq(channel)]
        for key in ['preferred', 'lead_ratio', 'wins', 'cv', 'shape_r']:
            row['historical_' + key] = old.iloc[0][key] if len(old) else np.nan
        row['insufficient'] = a.count().min() < 3
        row['weak_specificity'] = row['left_ratio'] < 1.25 if pd.notna(row['left_ratio']) else np.nan
        row['few_wins'] = row['left_wins'] < 3
        row['unstable_amp'] = cv > .30 if pd.notna(cv) else np.nan
        row['unstable_shape'] = shape < .50 if pd.notna(shape) else np.nan
        records.append(row)
    return pd.DataFrame(records)


def load_onset(source, start, duration):
    grid = np.arange(-.6, min(2, duration - 1), DT)
    values, valid = source.sample((start + grid)[:, None], 0)
    force = values[:, 0]
    total = force.sum(axis=1)
    ratio = np.divide(force[:, 0], total, out=np.full(len(total), np.nan), where=total > 1)
    before = grid < -1e-8
    pre = ratio[before]
    if not np.isfinite(pre).all() or not source.sample((start + grid[before][::-1])[None, :], 0)[1][0]:
        return np.nan, 'missing_baseline'
    if np.ptp(pre) >= .08:
        return np.nan, 'unstable_baseline'
    # A qualifying run must also span continuous original observations.
    detected = (grid >= -1e-8) & valid & (np.abs(ratio - np.median(pre)) > .05)
    for i in np.flatnonzero(np.convolve(detected, np.ones(4, dtype=int), 'valid') == 4):
        segment = start + grid[i:i + 4][None, ::-1]
        if source.sample(segment, 0)[1][0]:
            return max(0., grid[i]), 'detected'
    return np.nan, 'no_sustained_excursion'


def scores(predictions):
    rows = []
    for (task, model), group in predictions.groupby(['task', 'model']):
        labels = {'four': sorted(DIRECTIONS), 'left_rest': ['left', 'other'], 'left_right': ['left', 'right']}[task]
        for fold, g in [('all', group), *group.groupby('fold')]:
            rows.append(dict(task=task, model=model, fold=fold, n=len(g), n_left=g.true.eq('left').sum(),
                             ba=balanced_accuracy_score(g.true, g.pred) if g.true.nunique() == len(labels) and len(labels) >= 2 else np.nan,
                             macro_f1=f1_score(g.true, g.pred, labels=labels, average='macro', zero_division=0) if g.true.nunique() == len(labels) else np.nan,
                             left_recall=recall_score(g.true.eq('left'), g.pred.eq('left'), zero_division=0) if g.true.eq('left').any() else np.nan,
                             left_precision=precision_score(g.true.eq('left'), g.pred.eq('left'), zero_division=0),
                             labels=' '.join(labels), matrix=json.dumps(confusion_matrix(g.true, g.pred, labels=labels).tolist())))
    return pd.DataFrame(rows)


def run(f, trials, force, repeat, selection, output):
    x, cue, load, onset_rows = [], [], [], []
    for tr in trials:
        feat = f[(f.trial == tr.round) & f.direction.eq(tr.direction)].set_index('channel').reindex(range(1, 17))
        base_grid = np.linspace(0, tr.duration, 101)
        vector = np.array([waveform_features(w, base_grid, i) for w, i in zip(tr.curves, feat.iemg_mV_s)])
        vector[:, :1] = feat.mean_mV.to_numpy()[:, None]
        vector[:, 2:4] = feat[['peak_mV', 'peak_s']].to_numpy()
        x.append(vector)
        onset, reason = (load_onset(force, tr.start, tr.duration) if tr.direction in DIRECTIONS[:2]
                         else (np.nan, 'no_verified_sagittal_marker'))
        onset_rows.append(dict(trial=tr.round, direction=tr.direction, onset_s=onset, status=reason))
        for offset, samples in [(0., cue), (onset, load)]:
            grid = np.linspace(0, 1, 41)
            samples.append(np.stack([np.interp(grid + offset, base_grid, w)
                                     if np.isfinite(offset) else np.full(len(grid), np.nan) for w in tr.curves]))
    onsets = pd.DataFrame(onset_rows)
    onsets.to_csv(output / 'onsets.csv', index=False)
    x, cue, load = map(np.array, (x, cue, load))
    rounds = np.array([tr.round for tr in trials])
    dirs = np.array([tr.direction for tr in trials])
    paired = onsets.onset_s.notna().to_numpy()
    shape_rows = []
    for direction in DIRECTIONS[:2]:
        for c in range(16):
            matched = paired & (dirs == direction) & np.isfinite(cue[:, c]).all(axis=1)
            n = int(matched.sum())
            if n >= 3:
                a, b = [np.median(np.corrcoef(arr[matched, c])[np.triu_indices(n, 1)]) for arr in (cue, load)]
                shape_rows.append([direction, c + 1, n, a, b, b - a])
    pd.DataFrame(shape_rows, columns=['direction', 'channel', 'n', 'cue_r', 'onset_r', 'delta_r']).to_csv(output / 'onset_repeatability.csv', index=False)
    rows, candidates, complete = [], [], []

    def record(task, name, train, test, design, selected=''):
        if test.any() and train.any() and np.unique(y[train]).size >= 2:
            guesses = fit(design, y, train, test)
            for i, pred in zip(np.flatnonzero(test), guesses):
                rows.append(dict(task=task, model=name, fold=rounds[i], direction=dirs[i],
                                 true=y[i], pred=pred, selected_channels=selected))

    for task in ('four', 'left_rest', 'left_right'):
        y = np.where(dirs == 'left', 'left', 'other') if task == 'left_rest' else dirs
        include = np.isin(dirs, DIRECTIONS[:2]) if task == 'left_right' else np.ones(len(y), bool)
        for fold, train, test, inner in rounds_split(rounds):
            train, test = train & include, test & include
            channel_scores = []
            for c in range(16):
                guesses, truths = [], []
                for val, ti, vi in inner:
                    ti, vi = ti & include, vi & include
                    guesses.extend(fit(x[:, c], y, ti, vi))
                    truths.extend(y[vi])
                acc = balanced_accuracy_score(truths, guesses)
                candidates.append([task, fold, c + 1, acc])
                channel_scores.append(acc)
            best = np.argmax(channel_scores)
            for name, features, ch in [('single', x[:, best], str(best + 1)),
                                       ('glutes', x[:, [0, 8]], '1,9'),
                                       ('all', x, ''), ('bilateral', bilateral(x), ''),
                                       ('qc_only', np.isfinite(x[:, :, 0]).astype(float), '')]:
                record(task, name, train, test, features, ch)
            # Train-selected channels must be present in every training trial. Incomplete test
            # rows abstain for all paired comparisons and never affect the channel set.
            ch = np.isfinite(x[train]).all(axis=(0, 2))
            usable = test & np.isfinite(x[:, ch]).all(axis=(1, 2))
            selected = ','.join(map(str, np.flatnonzero(ch) + 1))
            complete.append([task, fold, selected, int(test.sum()), int(usable.sum()) if ch.any() else 0])
            if ch.any():
                record(task, 'always_observed', train, usable, x[:, ch], selected)
            if task == 'left_right' and np.unique(rounds[train & paired]).size >= 2:
                for name, arr in [('matched_cue', cue), ('matched_onset', load)]:
                    grid = np.linspace(0, 1, 41)
                    design = np.stack([np.stack([waveform_features(w, grid) for w in trial]) for trial in arr])
                    record(task, name, train & paired, test & paired, bilateral(design))
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'class_predictions.csv', index=False)
    scores(frame).to_csv(output / 'class_scores.csv', index=False)
    pd.DataFrame(candidates, columns=['task', 'fold', 'channel', 'inner_ba']).to_csv(output / 'single_selection.csv', index=False)
    pd.DataFrame(complete, columns=['task', 'fold', 'channels', 'eligible_trials', 'scored_trials']).to_csv(output / 'classification_complete_coverage.csv', index=False)
    diagnostics(f, repeat, selection).to_csv(output / 'left_diagnostics.csv', index=False)
    return frame
