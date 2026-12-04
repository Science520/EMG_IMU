"""Regenerate the historical analyses in a separate output tree."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'code'))
import mechanics
import process
import rq1
import rq2


def check(new, archive):
    pd.testing.assert_frame_equal(new, archive, check_dtype=False, rtol=1e-8, atol=1e-11)


def regenerate(output):
    output.mkdir(parents=True, exist_ok=True)
    process.OUT = mechanics.OUT = rq1.OUT = rq2.OUT = output
    rows, qc, waves = [], [], []
    for folder in sorted((ROOT / 'EMG').glob('20*')):
        f, q, w = process.session(folder)
        rows.extend(f)
        qc.extend(q)
        waves.extend(w)
    f = pd.DataFrame(rows)
    q = pd.DataFrame(qc)
    w = pd.DataFrame(waves, columns=['subject', 'channel', 'trial', 'direction', *map(str, range(101))])
    archive = ROOT / 'results'
    for name, frame in [('features.csv', f), ('quality.csv', q), ('profiles.csv.gz', w)]:
        frame.to_csv(output / name, index=False)
        check(pd.read_csv(output / name), pd.read_csv(archive / name))
    # Read back using the historical entry point's CSV precision.
    valid = pd.read_csv(output / 'features.csv').query('exclude.isna()')
    w = pd.read_csv(output / 'profiles.csv.gz')
    repeat, select = rq1.summarize(valid, w)
    check(repeat, pd.read_csv(archive / 'repeatability.csv'))
    check(select, pd.read_csv(archive / 'selectivity.csv'))
    print(f'RQ1 verified: {len(w)} valid profiles, {select.candidate.sum()} candidates', flush=True)
    dots = mechanics.dots()
    for sid, start in [('P4', '104117'), ('P5', '113654')]:
        folder = next((ROOT / 'EMG').glob(f'*-{start}-*'))
        plate, origin = mechanics.force(folder)
        if sid == 'P4':
            trials = pd.read_csv(folder / 'trials.csv')
            beta = mechanics.sync(dots, plate, trials.loc[trials.phase_id.eq('oneset'), 'issued_host_s'] - origin)
            for device, native in sorted(dots.items()):
                xyz = mechanics.sample(native.elapsed_s.to_numpy() + beta, native[mechanics.AXES].to_numpy(), plate.pc_time_s.to_numpy())
                for axis, values in zip(mechanics.AXES, xyz.T):
                    plate[f'{device}_{axis.lower()}'] = values
        name = 'force_imu_P4_PROVISIONAL.csv.gz' if sid == 'P4' else 'force_P5.csv.gz'
        plate.to_csv(output / name, index=False)
        check(pd.read_csv(output / name), pd.read_csv(archive / name))
    folds = []
    for sid, subject in valid.groupby('subject'):
        paired, motion = rq2.design(sid, subject, w[w.subject.eq(sid)])
        check(paired, pd.read_csv(archive / f'{sid}_paired.csv.gz'))
        folds.extend(rq2.fit(sid, paired, motion))
        print(f'{sid} RQ2 pairing and Ridge: {len(paired)} rows, {len(motion)} IMU dimensions', flush=True)
    folds = pd.DataFrame(folds)
    check(folds, pd.read_csv(archive / 'rq2_folds.csv'))
    folds.to_csv(output / 'rq2_folds.csv', index=False)
    for keys, name in [(['subject', 'channel', 'model'], 'rq2_channels'),
                       (['subject', 'direction', 'channel', 'model'], 'rq2_directions')]:
        g = folds.groupby(keys)[['n', 'sse', 'baseline_sse', 'sum_y', 'sum_y2']].sum()
        g['r2_oof'] = 1 - g.sse / (g.sum_y2 - g.sum_y**2 / g.n)
        g['skill_vs_train_mean'] = 1 - g.sse / g.baseline_sse
        g['rmse_mV'] = np.sqrt(g.sse / g.n)
        g.reset_index().to_csv(output / f'{name}.csv', index=False)
        check(g.reset_index(), pd.read_csv(archive / f'{name}.csv'))
    print(f'Historical RQ2 verified: {len(folds)} scored fold-direction-channel-modality combinations', flush=True)


if __name__ == '__main__':
    regenerate(Path(sys.argv[1]).resolve())
