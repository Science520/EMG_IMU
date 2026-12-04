"""Run a participant from the regenerated archive and original sensor streams."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import classification
from data import CONFIG, DIRECTIONS, ROUNDS, sources, verify_causality
import realtime
import regression


@dataclass
class Trial:
    round: int
    direction: str
    start: float
    duration: float
    curves: np.ndarray


def run(sid, baseline, output):
    output.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(baseline / 'features.csv').query('subject == @sid')
    w = pd.read_csv(baseline / 'profiles.csv.gz').query('subject == @sid')
    repeat = pd.read_csv(baseline / 'repeatability.csv').query('subject == @sid')
    selection = pd.read_csv(baseline / 'selectivity.csv').query('subject == @sid')
    folder, origin, source = sources(sid, baseline)
    trials, audit = [], []
    for (rnd, direction), group in f.groupby(['trial', 'direction']):
        assert len(group) == 16 and group.channel.nunique() == 16
        (a, b), = group[['start_host_s', 'end_host_s']].drop_duplicates().to_numpy()
        curves = w[(w.trial == rnd) & w.direction.eq(direction)].set_index('channel').reindex(range(1, 17)).iloc[:, 3:].to_numpy(float)
        valid = group.sort_values('channel').exclude.isna().to_numpy()
        assert curves.shape == (16, 101)
        np.testing.assert_equal(np.isfinite(curves).all(axis=1), valid)
        trials.append(Trial(rnd, direction, a - origin, b - a, curves))
        audit.append(dict(subject=sid, trial=rnd, direction=direction, start_pc_s=a-origin, duration_s=b-a,
                          valid_channels=valid.sum(), channels=','.join(map(str, np.flatnonzero(valid) + 1)),
                          full_channel_trial=valid.all()))
    assert {(tr.round, tr.direction) for tr in trials} == {(r, d) for r in ROUNDS for d in DIRECTIONS}
    pd.DataFrame(audit).to_csv(output / 'trial_audit.csv', index=False)
    sensor_rows = []
    for name, stream in source.items():
        delta = np.diff(stream.clock)
        sensor_rows.append(dict(source=name, dimensions=stream.values.shape[1], samples=len(stream.clock),
                                median_hz=1 / np.median(delta), first_pc_s=stream.clock[0], last_pc_s=stream.clock[-1],
                                gaps_over_limit=stream.breaks[-1], invalid_rows=stream.bad[-1]))
    pd.DataFrame(sensor_rows).to_csv(output / 'native_sources.csv', index=False)
    print(f'{sid} starts: {len(trials)} trials, {f.exclude.isna().sum()}/256 valid channel-trials, {len(source)-1} DOT streams', flush=True)
    pred = classification.run(f, trials, source['force'], repeat, selection, output)
    assert not pred.duplicated(['task', 'model', 'fold', 'direction']).any()
    assert len(pred.query("task=='four' and model=='all'")) == 16
    print(f'{sid} Q1: {len(pred)} predictions, including sensitivity controls', flush=True)
    rows = regression.run(trials, source, output)
    print(f'{sid} Q2: {rows} verified prediction records', flush=True)
    if sid == 'P1':
        realtime.run(trials, source['force'], folder, origin, output)
        print(f'{sid} causal EMG reference verified', flush=True)


def verify_train_only():
    rng = np.random.default_rng(CONFIG['seed'])
    rounds = np.repeat(ROUNDS, 8)
    train, test = rounds != 4, rounds == 4
    x = rng.normal(size=(len(rounds), 3))
    x[2, 1] = np.nan
    features = np.nan_to_num(x)
    y = rng.normal(size=(len(rounds), 4))
    y[0, 0] = np.nan
    labels = np.tile(['left', 'other'], len(rounds) // 2)
    first_class = classification.fit(x, labels, train, test)
    for rank in [0, 2]:
        initial, baseline, scale = regression.regress(features, y, rounds, train, test, 10, rank)
        altered = y.copy()
        altered[test] += 10_000
        changed = features.copy()
        changed[-1] += 10_000
        pred, mean, sd = regression.regress(changed, altered, rounds, train, test, 10, rank)
        np.testing.assert_allclose(pred[:-1], initial[:-1])
        np.testing.assert_allclose(mean, baseline)
        np.testing.assert_allclose(sd, scale)
    labels[test] = 'other'
    x[-1] += 10_000
    np.testing.assert_array_equal(classification.fit(x, labels, train, test)[:-1], first_class[:-1])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('subjects', nargs='+', choices=['P1', 'P2', 'P3', 'P4', 'P5'])
    args = parser.parse_args()
    verify_causality()
    verify_train_only()
    print(f'Native history and training isolation tests passed, seed={CONFIG["seed"]}', flush=True)
    for sid in args.subjects:
        run(sid, args.output / 'baseline', args.output / sid)
