"""Read new fold predictions and produce participant-level contrasts and figures."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classification import scores
from data import DT, process
from processed import SUBJECTS

CONTRASTS = {
    'Axis-history − Axis-current': ('Axis-history', 'Axis-current'),
    'Norm-history − Norm-current': ('Norm-history', 'Norm-current'),
    'Axis-current − Norm-current': ('Axis-current', 'Norm-current'),
    'Axis-history − Norm-history': ('Axis-history', 'Norm-history'),
    'Force-history − Force-current': ('Force-history', 'Force-current'),
    'Joint − Legacy': ('M2-joint', 'M2-legacy'),
    'Joint − Ridge on joint window': ('M2-joint', 'Ridge-joint-window'),
}


def read(root, filename):
    return pd.concat([pd.read_csv(root / sid / filename).assign(subject=sid) for sid in SUBJECTS],
                     ignore_index=True)


def paired(table, keys):
    wide = table.pivot(index=keys, columns='model', values=['r2', 'rmse_mV', 'skill'])
    blocks = []
    for label, (a, b) in CONTRASTS.items():
        valid = wide[('rmse_mV', a)].notna() & wide[('rmse_mV', b)].notna()
        x = wide.loc[valid]
        diff = {f'delta_{m}': x[(m, a)] - x[(m, b)] for m in ['r2', 'rmse_mV', 'skill']}
        blocks.append(pd.DataFrame(diff).reset_index().assign(contrast=label))
    return pd.concat(blocks, ignore_index=True)


def grouped(table, keys):
    return table.groupby(keys).agg(
        combinations=('delta_rmse_mV', 'size'), median_delta_r2=('delta_r2', 'median'),
        median_delta_rmse_mV=('delta_rmse_mV', 'median'), median_delta_skill=('delta_skill', 'median'),
        rmse_win_fraction=('delta_rmse_mV', lambda x: (x < -1e-12).mean())).reset_index()


def figures(root, direction, pooled, clips):
    labels = list(CONTRASTS)[:4]
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    for ax, label in zip(axs.flat, labels):
        s = direction[direction.contrast.eq(label)]
        pivot = s.pivot_table(index=['subject','direction'], columns='modality',
                              values='rmse_win_fraction').sort_index()
        for i, modality in enumerate(['imu','fusion']):
            ax.scatter(np.arange(len(pivot)) + i * .18, pivot[modality], label=modality, s=22)
        ax.set_xticks(range(len(pivot)), [f'{p} {d[:1].upper()}' for p,d in pivot.index], rotation=60)
        ax.set_ylim(-.05, 1.05)
        ax.axhline(.5, color='.6')
        ax.set_ylabel('Channel fraction with lower RMSE')
        ax.set_title(label)
    axs[0,0].legend()
    fig.savefig(root/'factorial.png', dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for ax, label in zip(axs, list(CONTRASTS)[-2:]):
        view = pooled[pooled.contrast.eq(label)].pivot(index='subject', columns='modality', values='median_delta_r2')
        view.plot.bar(ax=ax, rot=0)
        ax.set_title(label)
        ax.set_ylabel('Median paired change in pooled R²')
        ax.axhline(0,color='black',lw=.6)
    fig.savefig(root/'low_rank.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for sid, view in clips.groupby('subject'):
        ax.scatter(view.negative_fraction, -view.delta_rmse_mV, s=14, alpha=.45, label=sid)
    ax.set_xlabel('Negative raw predictions (fraction)')
    ax.set_ylabel('RMSE decrease after clipping (mV)')
    ax.legend()
    fig.savefig(root/'nonnegative.png', dpi=160)
    plt.close(fig)


def envelopes(root, metrics):
    view = metrics.query("subject=='P4' and modality=='fusion' and direction=='left' and model=='Axis-history' and output_version=='raw' and channel not in [1,9]")
    eligible = view[view.folds.ge(3)].dropna(subset='r2')
    best, worst = [int(i) for i in [eligible.loc[eligible.r2.idxmax(), 'channel'],
                                    eligible.loc[eligible.r2.idxmin(), 'channel']]]
    examples = [(s, c) for s,c in [('P1',1),('P1',9),('P4',1),('P4',9),('P4',best),('P4',worst)]]
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), layout='constrained')
    for ax, (sid, c) in zip(axs.flat, examples):
        f = pd.read_csv(root/sid/'predictions.csv.gz')
        f = f.query("scope=='common' and modality=='fusion' and direction=='left' and model=='Axis-history' and channel==@c")
        f = f[f.fold.eq(f.fold.min())].copy()
        f['tick'] = np.rint((f.pc_s-f.start_pc_s)/DT).astype(int)
        series = f.set_index('tick')[['true','pred','nonnegative']]
        series = series.reindex(range(series.index.min(), series.index.max()+1))
        for var, label, color, style in [('true','Offline EMG','black','-'), ('pred','Raw','#286ca6','-'),
                                         ('nonnegative','Nonnegative','#d55e00','--')]:
            ax.plot(series.index*DT, series[var], color=color, label=label, linestyle=style)
        ax.axhline(0,color='.7',lw=.5)
        ax.set(xlabel='Seconds from cue', ylabel='mV', title=f'{sid} CH{c}, left, held-out round {f.fold.min()}')
    axs[0,0].legend()
    fig.savefig(root/'envelopes_v2.png', dpi=160)
    plt.close(fig)
    return best, worst


def summarize(root):
    all_scores = {}
    for tier, keys in [('direction', ['direction']), ('pooled', []), ('fold', ['direction','fold'])]:
        data = read(root, f'metrics_{tier}.csv')
        data['muscle'] = data.channel.map(lambda c: ('左' if c <= 8 else '右') + process.MUSCLES[(c-1)%8])
        data.to_csv(root / f'all_{tier}.csv', index=False)
        all_scores[tier] = data
    key = ['subject','modality','channel']
    g = {name: table.query("scope=='common' and output_version=='raw'") for name,table in all_scores.items()}
    directions = grouped(paired(g['direction'], key + ['direction']), ['subject','direction','modality','contrast'])
    pools = grouped(paired(g['pooled'], key), ['subject','modality','contrast'])
    folds = grouped(paired(g['fold'], key + ['fold','direction']), ['subject','modality','fold','contrast'])
    for name, table in [('direction',directions), ('pooled',pools), ('fold',folds)]:
        table.to_csv(root/f'contrasts_{name}.csv', index=False)

    def clip_delta(table, keys):
        names=['rmse_mV','r2','skill']
        joined = table.pivot(index=keys, columns='output_version', values=names)
        delta = pd.DataFrame({f'delta_{m}':joined[(m,'nonnegative')]-joined[(m,'raw')] for m in names}).reset_index()
        raw = table.query("output_version=='raw'")
        stats = delta.merge(raw[keys+['negative_fraction','minimum_raw_mV']], on=keys, validate='one_to_one')
        assert (stats.delta_rmse_mV <= 1e-12).all()
        return stats

    full_clip = clip_delta(all_scores['direction'], key+['direction','scope','model'])
    full_clip.to_csv(root/'nonnegative_by_channel.csv',index=False)
    clips = clip_delta(all_scores['pooled'].query("scope=='common'"), key + ['model'])
    clip_summary = clips.groupby('subject').agg(
        combinations=('delta_rmse_mV','size'), median_negative_fraction=('negative_fraction','median'),
        max_negative_fraction=('negative_fraction','max'), minimum_raw_mV=('minimum_raw_mV','min'),
        median_delta_r2=('delta_r2','median'), median_delta_skill=('delta_skill','median'),
        median_delta_rmse_mV=('delta_rmse_mV','median'),
        fraction_improved=('delta_rmse_mV',lambda x:(x < -1e-12).mean()))
    clip_summary.to_csv(root/'nonnegative_summary.csv')

    cp = read(root,'class_predictions.csv')
    cp = cp[cp.task.eq('left_rest')]
    by = read(root,'class_scores.csv').query("task=='left_rest' and fold=='all'")
    classified = []
    for sid, block in cp.groupby('subject'):
        rows = block[block.model.eq('always_observed')][['fold','direction']]
        assert not rows.duplicated().any()
        classified.append(scores(block.merge(rows, on=['fold','direction'])).query("fold=='all'").assign(subject=sid))
    matched = pd.concat(classified)
    matched.to_csv(root/'q1_matched.csv',index=False)
    by.to_csv(root/'q1_full.csv',index=False)
    cohort = read(root, 'classification_complete_coverage.csv').query("task=='left_rest'")
    left = (cp.query("model=='always_observed'").assign(left=lambda x: x.true.eq('left'))
            .groupby(['subject','fold']).left.sum().rename('left').reset_index())
    cohort = cohort.merge(left,on=['subject','fold'],how='left',validate='one_to_one')
    cohort['left'] = cohort.left.fillna(0).astype(int)
    cohort.to_csv(root/'q1_channels.csv',index=False)

    opt = read(root, 'optimization.csv')
    opt_summary = opt.groupby(['subject','validation','chosen','success','status']).size().rename('fits').reset_index()
    opt_summary.to_csv(root/'optimization_summary.csv',index=False)
    figs = ['factorial.png','low_rank.png','nonnegative.png','envelopes_v2.png']
    figures(root,directions,pools,clips)
    best,worst = envelopes(root,g['direction'])
    for name in figs:
        assert plt.imread(root/name).size > 0

    def tab(title, d):
        return f'## {title}\n\n' + d.round(4).to_markdown() + '\n'
    report = ['# 新版实验复算结果\n',
              tab('Q1 全协议试次 BA',by.pivot(index='subject',columns='model',values='ba')),
              tab('Q1 无填补子集 BA（各方法用相同试次）',matched.pivot(index='subject',columns='model',values='ba')),
              tab('Q1 无填补试次数与左移次数',matched.query("model=='always_observed'").set_index('subject')[['n','n_left']]),
              tab('Q2 共同覆盖，合并方向的通道 R² 中位数',g['pooled'].pivot_table(
                  index=['subject','modality'],columns='model',values='r2',aggfunc='median')),
              tab('四组 Ridge 的配对变化（通道中位数 ΔR²）',pools.pivot(
                  index=['subject','modality'],columns='contrast',values='median_delta_r2')),
              tab('按留出折检查低秩模型（下降 RMSE 的通道×方向比例）',
                  folds[folds.contrast.eq('Joint − Ridge on joint window')].pivot(
                      index=['subject','modality'],columns='fold',values='rmse_win_fraction')),
              tab('非负截断的变化（mV）',clip_summary),
              f'包络弱强案例按 P4 左移融合 Axis-history 至少三折的通道 R² 排序，强 CH{best}、弱 CH{worst}。\n']
    (root/'tables_zh.md').write_text('\n'.join(report),encoding='utf-8')
    print(f'Validated {len(full_clip)} signed/clipped direction combinations and {len(figs)} figures',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    summarize(parser.parse_args().output)
