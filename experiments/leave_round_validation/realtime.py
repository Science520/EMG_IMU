"""Limited real-time-feasible targets, referenced to native EMG sample time."""
import json

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from data import DT, process, rounds_split
from regression import regress, scores


def causal_envelope(raw, fs):
    filtered = sosfilt(butter(4, 20, 'highpass', fs=fs, output='sos'), raw)
    return sosfilt(butter(2, 5, fs=fs, output='sos'), np.abs(filtered))


def receipt_timing(folder, sample_time, anchor, output):
    lag = []
    for path in sorted((folder / 'native/emg/chunks').glob('*.npz')):
        with np.load(path) as chunk:
            channel = chunk['tags'] == 0
            lag.append(chunk['rx_ns'][channel] * 1e-9 + anchor
                       - sample_time[chunk['index'][channel].astype(int)])
    values = np.concatenate(lag)
    out = pd.DataFrame({'quantity': ['median', 'p95', 'max'],
                        'CH1_sdk_receipt_minus_fitted_sample_ms': 1000 * np.percentile(values, [50, 95, 100])})
    out.to_csv(output / 'realtime_CH1_receipt_timing.csv', index=False)


def prepare(trials, source, folder, origin, output):
    clock = json.loads((folder / 'streams.json').read_text())['emg/ch_01']['sdk_clock_anchor']
    anchor = clock['platform_perf_counter_s'] - clock['sdk_monotonic_s']
    adc, time, fs, _ = process.native(folder, anchor)
    receipt_timing(folder, time, anchor, output)
    cal = next(c for c in json.loads((folder / 'calibration/emg_sdk_metadata.json').read_text())['channels'] if c['tag'] == 0)
    signal = np.sin(np.arange(2000) / 10)
    prefix = causal_envelope(signal, fs)[:1000]
    signal[1000:] += 100
    np.testing.assert_array_equal(prefix, causal_envelope(signal, fs)[:1000])
    items, features = [], []
    for tr in trials:
        if not np.isfinite(tr.curves[0]).all():
            continue
        start = tr.start + origin
        a, b = np.searchsorted(time, [start - 1, start + tr.duration])
        raw = adc[0, a:b].astype(float)
        if len(raw) == 0 or not np.isfinite(raw).all():
            continue
        envelope = causal_envelope((raw - raw[0]) * cal['gain'], fs)
        query = np.arange(tr.start + .275, tr.start + tr.duration, DT)
        force, valid = source.sample(query[:, None] - DT * np.arange(11), tr.start)
        emg_index = np.searchsorted(time[a:b] - origin, query[valid], side='right') - 1
        assert (time[a:b][emg_index] - origin <= query[valid]).all()
        items.append(pd.DataFrame(dict(fold=tr.round, direction=tr.direction, pc_s=query[valid], true=envelope[emg_index])))
        features.append(force[valid][:, [0, 5, 10]].reshape(-1, 6))
    index = pd.concat(items, ignore_index=True)
    x = np.vstack(features)
    return index, x


def predict(index, x, output):
    y, rounds = index.true.to_numpy()[:, None], index.fold.to_numpy()
    rows = []
    for fold, tr, te, _ in rounds_split(rounds):
        for name, inputs in [('M0', x[:, :2]), ('M1_250', x)]:
            pred, mean, _ = regress(inputs, y, rounds, tr, te, 10)
            rows.append(index[te].assign(model=name, pred=pred[:, 0], mean_train=mean[0]))
    frame = pd.concat(rows)
    frame.to_csv(output / 'realtime_CH1.csv.gz', index=False)
    scores(frame, ['model']).to_csv(output / 'realtime_CH1_scores.csv', index=False)


def run(trials, source, folder, origin, output):
    predict(*prepare(trials, source, folder, origin, output), output)
