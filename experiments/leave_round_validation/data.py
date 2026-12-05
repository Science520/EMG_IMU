"""Trial identities, original clocks, and causal mechanical sampling."""
from dataclasses import dataclass
import json

from baselines import HERE, ROOT, mechanics, process
import numpy as np
import pandas as pd

CONFIG = json.loads((HERE / 'config.json').read_text())
DIRECTIONS = CONFIG['directions']
ROUNDS = CONFIG['rounds']
DT = 1 / CONFIG['grid_hz']
GAP = CONFIG['maximum_source_gap_s']
WINDOWS = CONFIG['windows_ms']


@dataclass
class Source:
    clock: np.ndarray
    values: np.ndarray
    bad: np.ndarray
    breaks: np.ndarray

    @classmethod
    def from_frame(cls, frame, time, columns, offset=0):
        clock = frame[time].to_numpy() + offset
        values = frame[columns].to_numpy(float)
        assert np.isfinite(clock).all() and np.all(np.diff(clock) >= 0)
        return cls(clock, values,
                   np.r_[0, np.cumsum(~np.isfinite(values).all(axis=1))],
                   np.r_[0, np.cumsum(np.diff(clock) > GAP)])

    def sample(self, query, earliest):
        """Require uninterrupted raw observations from the oldest lag to the prediction."""
        assert query.ndim == 2 and np.all(np.diff(query, axis=1) <= 0)
        ix = np.searchsorted(self.clock, query, side='right') - 1
        safe = ix.clip(min=0)
        last, first = safe[:, 0], safe[:, -1]
        times = self.clock[safe]
        valid = ((ix[:, -1] >= 0) & (times[:, -1] >= earliest - 1e-8)
                 & ((query - times) <= GAP + 1e-9).all(axis=1)
                 & (self.bad[last + 1] == self.bad[first])
                 & (self.breaks[last] == self.breaks[first]))
        assert (times[valid] <= query[valid]).all()
        values = self.values[safe].copy()
        values[~valid] = np.nan
        return values, valid


def sources(sid, baseline):
    start = next(k for k, v in process.IDS.items() if v == sid)
    folder = next((ROOT / 'EMG').glob(f'*-{start}-*'))
    force, origin = mechanics.force(folder)
    result = {'force': Source.from_frame(force, 'pc_time_s', mechanics.FORCE)}
    if sid in CONFIG['imu']:
        pattern, time, offset, valid = CONFIG['imu'][sid]
        where = baseline if sid == 'P4' else ROOT / 'IMU'
        files = sorted(where.glob(pattern))
        assert len(files) == 5
        for path in files:
            frame = pd.read_csv(path)
            if valid:
                frame.loc[~frame[valid].eq(True), mechanics.AXES] = np.nan
            result[path.name.removesuffix('.csv.gz')] = Source.from_frame(frame, time, mechanics.AXES, offset)
    return folder, origin, result


def windows(sources_by_name, times, start, *, signed_history=False):
    # Every 25 ms is checked for freshness, even where the FIR skips the lag.
    lag_grid = np.arange(max(WINDOWS) // round(DT * 1000) + 1) * DT
    query = times[:, None] - lag_grid
    source_data = {
        name: source.sample(query, start) for name, source in sources_by_name.items()
    }
    force, force_ok = source_data['force']
    total = force.sum(axis=2)
    load = np.divide(force[:, :, 0], total, out=np.full_like(total, np.nan), where=total > 1)
    force_ok &= np.isfinite(load).all(axis=1)
    enhanced = np.dstack([force, total, load])
    motion = [v for name, (v, _) in source_data.items() if name != 'force']
    out = {'force': (force[:, 0], enhanced, force_ok)}
    if motion:
        valid = np.logical_and.reduce([ok for name, (_, ok) in source_data.items() if name != 'force'])
        raw = np.concatenate(motion, axis=2)
        norms = np.stack([np.linalg.norm(block[..., span], axis=2)
                          for block in motion for span in [slice(0, 3), slice(3, 6)]], axis=2)
        out['imu'] = (raw[:, 0], norms, valid)
        out['fusion'] = (np.hstack([force[:, 0], raw[:, 0]]), np.dstack([enhanced, norms]), valid & force_ok)
    if signed_history and motion:
        out['imu_axis'] = (raw[:, 0], raw, valid)
        out['fusion_axis'] = (out['fusion'][0], np.dstack([enhanced, raw]), valid & force_ok)
    return out


def rounds_split(rounds):
    for fold in ROUNDS:
        train, test = rounds != fold, rounds == fold
        assert not (train & test).any()
        inner = []
        for val in ROUNDS:
            if val == fold:
                continue
            fit, valid = train & (rounds != val), train & (rounds == val)
            assert not (fit & valid | fit & test | valid & test).any()
            inner.append((val, fit, valid))
        yield fold, train, test, inner


def verify_causality():
    t = np.arange(100) / 60
    f = pd.DataFrame({'t': t, 'x': np.sin(t)})
    q = np.array([[.8, .75, .7], [1., .95, .9]])
    ref = Source.from_frame(f, 't', ['x']).sample(q, 0)[0]
    f.loc[f.t > .8, 'x'] += 500
    np.testing.assert_equal(ref[0], Source.from_frame(f, 't', ['x']).sample(q, 0)[0][0])
    f.loc[f.t.eq(.75), 'x'] = np.nan
    assert not Source.from_frame(f, 't', ['x']).sample(q, 0)[1][0]
    g = f.loc[~f.t.between(.7, .77)]
    assert not Source.from_frame(g, 't', ['x']).sample(q, 0)[1][0]
    assert not Source.from_frame(f, 't', ['x']).sample(q, .95)[1][1]
