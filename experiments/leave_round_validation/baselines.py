"""Rebuild preprocessing independently, with optional archive verification."""
from argparse import ArgumentParser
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
    check_inputs()
    rows, qc, waves = [], [], []
    folders = [next((ROOT / 'EMG').glob(f'*-{code}-*')) for code in process.IDS]
    for folder in sorted(folders):
        f, q, w = process.session(folder)
        rows.extend(f)
        qc.extend(q)
        waves.extend(w)
    f = pd.DataFrame(rows)
    q = pd.DataFrame(qc)
    w = pd.DataFrame(waves, columns=['subject', 'channel', 'trial', 'direction', *map(str, range(101))])
    for name, frame in [('features.csv', f), ('quality.csv', q), ('profiles.csv.gz', w)]:
        frame.to_csv(output / name, index=False)
    # Read back using the historical entry point's CSV precision.
    valid = pd.read_csv(output / 'features.csv').query('exclude.isna()')
    w = pd.read_csv(output / 'profiles.csv.gz')
    repeat, select = rq1.summarize(valid, w)
    print(f'RQ1 rebuilt: {len(w)} valid profiles, {select.candidate.sum()} candidates', flush=True)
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
    folds = []
    for sid, subject in valid.groupby('subject'):
        paired, motion = rq2.design(sid, subject, w[w.subject.eq(sid)])
        folds.extend(rq2.fit(sid, paired, motion))
        print(f'{sid} RQ2 pairing and Ridge: {len(paired)} rows, {len(motion)} IMU dimensions', flush=True)
    folds = pd.DataFrame(folds)
    folds.to_csv(output / 'rq2_folds.csv', index=False)
    for keys, name in [(['subject', 'channel', 'model'], 'rq2_channels'),
                       (['subject', 'direction', 'channel', 'model'], 'rq2_directions')]:
        g = folds.groupby(keys)[['n', 'sse', 'baseline_sse', 'sum_y', 'sum_y2']].sum()
        g['r2_oof'] = 1 - g.sse / (g.sum_y2 - g.sum_y**2 / g.n)
        g['skill_vs_train_mean'] = 1 - g.sse / g.baseline_sse
        g['rmse_mV'] = np.sqrt(g.sse / g.n)
        g.reset_index().to_csv(output / f'{name}.csv', index=False)
    print(f'Historical RQ2 rebuilt: {len(folds)} scored fold-direction-channel-modality combinations', flush=True)


def required_inputs():
    paths = []
    for start in process.IDS:
        folder = next((ROOT / 'EMG').glob(f'*-{start}-*'), None)
        if folder is None:
            paths.append((f'EMG/*-{start}-*', 'raw ADC session'))
            continue
        for relative in ['events.jsonl', 'trials.csv', 'session.json', 'streams.json',
                         'calibration/emg_sdk_metadata.json', 'native/emg/chunks/*.npz']:
            paths.append((f'{folder.relative_to(ROOT)}/{relative}', 'raw ADC and acquisition events'))
    paths.extend([
        ('IMU/20261125*/*/*.csv', 'raw DOT exports'),
        ('IMU/20261125*/*/*103954.csv', 'five P4 DOT devices'),
        ('IMU/*1028*/results/native*.gz', 'P1 prior native-time DOT preprocessing'),
        ('IMU/*1111*/results/native_113310*.gz', 'P2 prior native-time DOT preprocessing'),
        ('IMU/*1111*/results/native_121403*.gz', 'P3 prior native-time DOT preprocessing'),
        ('IMU/*1028*/results/mechanical_force*gz', 'P1 prior mechanical alignment'),
        ('IMU/*1111*/results/force_imu_S*gz', 'P2 prior mechanical alignment'),
        ('IMU/*1111*/results/force_imu_C*gz', 'P3 prior mechanical alignment'),
    ])
    return paths


def check_inputs():
    missing = []
    for pattern, role in required_inputs():
        found = [p for p in ROOT.glob(pattern) if p.is_file()]
        minimum = 5 if '/results/native' in pattern or '103954' in pattern else 1
        if len(found) < minimum:
            missing.append(f'{ROOT}/{pattern} ({role}, found {len(found)}, need {minimum})')
    if missing:
        raise SystemExit('Missing preprocessing inputs. Stage authorized lab files as described in DATA.md, '
                         'or use the processed bundle.\n' + '\n'.join(missing))
    print('Required preprocessing inputs present', flush=True)


def verify_archive(output, archive):
    names = ['features.csv', 'quality.csv', 'profiles.csv.gz', 'repeatability.csv', 'selectivity.csv',
             'force_imu_P4_PROVISIONAL.csv.gz', 'force_P5.csv.gz', 'rq2_folds.csv',
             'rq2_channels.csv', 'rq2_directions.csv', *[f'P{i}_paired.csv.gz' for i in range(1, 6)]]
    verified = 0
    for name in names:
        if not (archive / name).is_file():
            print(f'SKIP unavailable archive {archive / name}', flush=True)
            continue
        check(pd.read_csv(output / name), pd.read_csv(archive / name))
        verified += 1
    print(f'Archives matched: {verified}/{len(names)}', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ['rebuild', 'verify_archive']:
        command = sub.add_parser(name)
        command.add_argument('output', type=Path)
        if name == 'verify_archive':
            command.add_argument('archive', type=Path)
    sub.add_parser('check')
    args = parser.parse_args()
    if args.command == 'rebuild':
        regenerate(args.output.resolve())
    elif args.command == 'verify_archive':
        verify_archive(args.output, args.archive)
    else:
        check_inputs()
