"""Replay classification and both versions of mechanical predictions from the checked bundle."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import classification
from data import CONFIG, verify_causality
import factorial
import joint
import processed
import realtime
from run import verify_train_only


def main(bundle, output, subjects, ridge_only):
    processed.verify(bundle)
    verify_causality()
    verify_train_only()
    joint.verify(CONFIG['joint'])
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(bundle) as archive:
        f, w, repeat, select = [processed.read_table(archive, n) for n in processed.COMMON_FILES]
        for sid in subjects:
            out = output / sid
            out.mkdir(exist_ok=False)
            fs, ws, rs, ss = [processed.load_subject(table, sid) for table in [f, w, repeat, select]]
            trials = processed.trials_for(fs, ws)
            streams = processed.read_streams(archive, sid)
            print(f'{sid}: {len(trials)} trials, {len(streams)} mechanical streams', flush=True)
            classification.run(fs, trials, streams['force'], rs, ss, out)
            factorial.run(trials, streams, out, ridge_only)
            if sid == 'P1':
                causal = processed.read_table(archive, 'causal_CH1.csv')
                xcols = [f'x{i}' for i in range(6)]
                realtime.predict(causal.drop(columns=xcols), causal[xcols].to_numpy(), out)
                (out / 'realtime_CH1_receipt_timing.csv').write_bytes(archive.read('realtime_CH1_receipt_timing.csv'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--subjects', nargs='+', choices=processed.SUBJECTS, default=processed.SUBJECTS)
    parser.add_argument('--ridge-only', action='store_true')
    args = parser.parse_args()
    main(args.bundle, args.output, args.subjects, args.ridge_only)
