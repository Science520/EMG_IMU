"""Independent result checks against saved predictions and the version-one archive."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error

from data import CONFIG, DT
from processed import SUBJECTS


def verify(out, archive):
    total = 0
    for sid in SUBJECTS:
        folder = out / sid
        raw = pd.read_csv(folder / 'predictions.csv.gz', float_precision='round_trip')
        assert np.isfinite(raw.true).all() and raw.true.ge(0).all()
        np.testing.assert_array_equal(raw.nonnegative, raw.pred.clip(lower=0))
        total += len(raw)
        folds = pd.read_csv(folder / 'metrics_fold.csv')
        sample = folds.sample(min(40, len(folds)), random_state=CONFIG['seed'])
        for row in sample.itertuples():
            fields = ['scope', 'modality', 'channel', 'model', 'direction', 'fold']
            match = np.logical_and.reduce([raw[name].eq(getattr(row, name)) for name in fields])
            values = raw[match]
            y = values.true
            pred = values.pred if row.output_version == 'raw' else values.nonnegative
            sse = ((y-pred)**2).sum()
            ref = ((y-values.mean_train)**2).sum()
            assert row.n == len(y)
            np.testing.assert_allclose(row.seconds, len(y) * DT, atol=1e-12)
            np.testing.assert_allclose(row.rmse_mV, np.sqrt(mean_squared_error(y, pred)), atol=1e-12)
            if ref > 1e-14:
                np.testing.assert_allclose(row.skill, 1-sse/ref, atol=1e-9)
            if ((y-y.mean())**2).sum() > 1e-14:
                np.testing.assert_allclose(row.r2, r2_score(y,pred), atol=1e-9)
        inner = pd.read_csv(folder/'inner.csv')
        selected = pd.read_csv(folder/'selection.csv')
        assert not inner.fold.eq(inner.validation).any()
        assert (selected.train_points > 0).all() and (selected.test_points > 0).all()
        check = selected.groupby(['scope','modality','fold'])[['train_points','test_points']].nunique()
        assert check.eq(1).all().all()
        opt = pd.read_csv(folder/'optimization.csv')
        actual = opt[opt.validation.eq('outer') & opt.chosen]
        optim = selected[selected.model.eq('M2-joint')]
        assert len(actual) == len(optim)
        failed = int((~actual.success).sum())
        oldfile = archive / sid / 'reg_predictions.csv.gz'
        if oldfile.exists():
            old = pd.read_csv(oldfile).query("scope=='common' and model=='M0'").rename(columns={'trial':'fold'})
            new = raw.query("scope=='common' and model=='M0-archive-design'")
            keys = ['modality','fold','direction','channel','pc_s']
            old, new = [a.sort_values(keys) for a in [old, new]]
            assert len(old) == len(new)
            assert old[keys[:-1]].reset_index(drop=True).equals(new[keys[:-1]].reset_index(drop=True))
            np.testing.assert_allclose(old[['pc_s','pred','true','mean_train']],new[['pc_s','pred','true','mean_train']],
                                       rtol=1e-10,atol=1e-10)
            prior = pd.read_csv(archive/sid/'class_predictions.csv')
            now = pd.read_csv(folder/'class_predictions.csv')
            pd.testing.assert_frame_equal(now,prior)
            print(f'{sid}: archive M0 predictions and Q1 predictions match',flush=True)
        else:
            print(f'{sid}: no optional historical predictions, skipped matching',flush=True)
        print(f'{sid}: {len(raw)} point predictions, {len(sample)} metrics recomputed; '
              f'{failed}/{len(actual)} selected outer joint fits reached a non-success status',flush=True)
    print(f'Verified {total} point predictions across the five participants',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--archive',type=Path,default=Path('/nonexistent'))
    args=parser.parse_args()
    verify(args.output,args.archive)
