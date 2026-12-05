"""Create and validate the restricted, de-identified model input bundle."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from data import Source, sources
from run import Trial
import realtime

SUBJECTS = ['P1', 'P2', 'P3', 'P4', 'P5']
COMMON_FILES = ['features.csv', 'profiles.csv', 'repeatability.csv', 'selectivity.csv']
RT_FILES = ['causal_CH1.csv', 'realtime_CH1_receipt_timing.csv']
REQUIRED = set(COMMON_FILES + RT_FILES + [f'{sid}_mechanics.npz' for sid in SUBJECTS])


def trials_for(f, w):
    trials = []
    for (rnd, direction), group in f.groupby(['trial', 'direction']):
        (start, end), = group[['start_host_s', 'end_host_s']].drop_duplicates().to_numpy()
        curves = w[(w.trial == rnd) & (w.direction == direction)].set_index('channel').reindex(range(1, 17))
        values = curves[[str(i) for i in range(101)]].to_numpy()
        np.testing.assert_equal(np.isfinite(values).all(axis=1), group.sort_values('channel').exclude.isna())
        trials.append(Trial(rnd, direction, start, end - start, values))
    assert len(trials) == 16 and all(tr.duration > 1 for tr in trials)
    return trials


def load_subject(table, sid):
    return table[table.subject.eq(sid)].copy()


def build(baseline, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        f = pd.read_csv(baseline / 'features.csv')
        # Explicit allowlist; no identifiers, wall-clock values, ADC traces or source filenames.
        f = f[['subject', 'channel', 'muscle', 'trial', 'direction', 'start_host_s', 'end_host_s',
               'exclude', 'mean_mV', 'iemg_mV_s', 'peak_mV', 'peak_s']].copy()
        w = pd.read_csv(baseline / 'profiles.csv.gz')
        for sid in SUBJECTS:
            folder, origin, streams = sources(sid, baseline)
            keep = f.subject.eq(sid)
            f.loc[keep, ['start_host_s', 'end_host_s']] -= origin
            trials = trials_for(f.loc[keep], load_subject(w, sid))
            saved = {}
            for i, stream in enumerate(streams.values()):
                support = np.logical_or.reduce([(stream.clock >= t.start - .8)
                                                & (stream.clock <= t.start + t.duration) for t in trials])
                saved[f't{i}'] = stream.clock[support]
                saved[f'x{i}'] = stream.values[support]
            np.savez(root / f'{sid}_mechanics.npz', **saved)
            if sid == 'P1':
                idx, x = realtime.prepare(trials, streams['force'], folder, origin, root)
                for i in range(x.shape[1]):
                    idx[f'x{i}'] = x[:, i]
                idx.to_csv(root / 'causal_CH1.csv', index=False, float_format='%.17g')
            print(f'{sid}: {len(trials)} trial intervals and {len(streams)} mechanical streams', flush=True)
        # Only official participants appear; aborted-session counts remain in historical audit.
        for name, frame in [('features.csv', f), ('profiles.csv', w),
                            *[(n, pd.read_csv(baseline / n)) for n in COMMON_FILES[2:]]]:
            frame[frame.subject.isin(SUBJECTS)].to_csv(root / name, index=False, float_format='%.17g')
        manifest = []
        for name in sorted(REQUIRED):
            payload = (root / name).read_bytes()
            purpose = ('trial-window force and DOT axes' if name.endswith('.npz') else
                       'causal reference and receipt statistics' if name in RT_FILES else 'classification and historical Q1 reference')
            origin = ('native mechanical observations with fixed clock alignment' if name.endswith('.npz') else
                      'P1 causal native EMG/force processing' if name in RT_FILES else 'rebuild from lab ADC and event exports')
            manifest.append(dict(path=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                                 purpose=purpose, source=origin))
        with ZipFile(destination, 'x', compression=ZIP_DEFLATED) as archive:
            archive.writestr('manifest.json', json.dumps({'schema': 1, 'files': manifest}, indent=2) + '\n')
            for name in sorted(REQUIRED):
                archive.write(root / name, name)
    verify(destination)
    destination.chmod(0o600)
    with destination.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    destination.with_suffix('.sha256').write_text(f'{digest}  {destination.name}\n')
    print(f'Bundle ready for authorized local use: {destination}', flush=True)


def verify(path):
    if not path.is_file():
        raise SystemExit(f'Missing {path}. Obtain the authorized bundle from the lab or follow DATA.md to build it.')
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        assert manifest['schema'] == 1
        rows = manifest['files']
        assert {row['path'] for row in rows} == REQUIRED and len(rows) == len(REQUIRED)
        assert len(archive.namelist()) == len(REQUIRED) + 1 and set(archive.namelist()) == REQUIRED | {'manifest.json'}
        for row in rows:
            payload = archive.read(row['path'])
            if len(payload) != row['bytes'] or hashlib.sha256(payload).hexdigest() != row['sha256']:
                raise ValueError(f'Size or SHA-256 mismatch for {row["path"]}')
    print(f'Verified SHA-256 and size of {len(rows)} data members', flush=True)
    return rows


def read_table(archive, name):
    return pd.read_csv(archive.open(name), float_precision='round_trip')


def read_streams(archive, sid):
    with np.load(io.BytesIO(archive.read(f'{sid}_mechanics.npz')), allow_pickle=False) as packed:
        count = 1 if sid == 'P5' else 6
        assert set(packed.files) == {f'{field}{i}' for i in range(count) for field in ['x', 't']}
        result = {}
        for i in range(count):
            values = packed[f'x{i}']
            assert values.shape == (len(packed[f't{i}']), 2 if i == 0 else 6)
            frame = pd.DataFrame(values)
            frame['clock'] = packed[f't{i}']
            result['force' if i == 0 else f'dot{i}'] = Source.from_frame(frame, 'clock', list(range(values.shape[1])))
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build_parser = sub.add_parser('build')
    build_parser.add_argument('baseline', type=Path)
    for p in [build_parser, sub.add_parser('check')]:
        p.add_argument('bundle', type=Path)
    args = parser.parse_args()
    if args.command == 'build':
        build(args.baseline, args.bundle)
    else:
        verify(args.bundle)
