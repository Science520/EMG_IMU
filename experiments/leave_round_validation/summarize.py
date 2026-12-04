"""Collect auditable tables, regenerate figures and render the Chinese results."""
from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classification import scores as class_scores
from data import DT, ROUNDS, process

SUBJECTS = ['P1', 'P2', 'P3', 'P4', 'P5']


def load(out, filename):
    tables = [pd.read_csv(out / s / filename).assign(subject=s) for s in SUBJECTS]
    return pd.concat([table for table in tables if not table.empty], ignore_index=True)


def tab(frame):
    return frame.round(3).to_markdown()


def figure_confusion(out, a):
    fig, axes = plt.subplots(3, 5, figsize=(13, 8), layout='constrained')
    for axs, task in zip(axes, ['four', 'left_rest', 'left_right']):
        for ax, s in zip(axs, SUBJECTS):
            row, = a.query("task == @task and model == 'bilateral' and subject == @s").itertuples()
            matrix = np.array(json.loads(row.matrix))
            k = len(matrix)
            ax.imshow(matrix, vmin=0, vmax=matrix.sum(axis=1).max(), cmap='Blues')
            for i, j in np.ndindex(matrix.shape):
                ax.text(j, i, matrix[i, j], ha='center', va='center',
                        color='white' if matrix[i, j] > matrix.sum(axis=1).max() * .7 else 'black')
            ticks = ['Fwd' if x == 'forward' else 'Back' if x == 'backward' else x.title() for x in row.labels.split()]
            ax.set_xticks(range(k), ticks, rotation=25)
            ax.set_yticks(range(k), ticks)
            ax.set_title(s if task == 'four' else task.replace('_', ' '))
    fig.supxlabel('Predicted class')
    fig.supylabel('Observed class')
    fig.savefig(out / 'confusion.png', dpi=180)
    plt.close(fig)


def figure_models(out, pooled, direction):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout='constrained')
    order = ['M0', 'instant_tuned', 'M1', 'M2']
    for ax, table, title in zip(axes, [pooled, direction.query("direction=='left'")],
                                ['Pooled directions', 'Left shift only']):
        summary = table.pivot_table(index=['subject', 'modality'], columns='model', values='r2', aggfunc='median')
        summary[order].plot.bar(ax=ax, rot=35)
        ax.axhline(0, color='black', lw=.7)
        ax.set_ylabel('Median channel R²')
        ax.set_title(title)
    fig.savefig(out / 'model_comparison.png', dpi=180)
    plt.close(fig)


def figure_envelopes(out, directional):
    # Fixed left glute examples plus mechanically strongest and weakest P4 left channels under M0.
    p4 = directional.query("subject=='P4' and modality=='fusion' and direction=='left' and model=='M0' and channel not in [1,9]").dropna(subset='r2')
    examples = [('P1', 1), ('P1', 9), ('P4', 1), ('P4', 9),
                ('P4', int(p4.loc[p4.r2.idxmax(), 'channel'])), ('P4', int(p4.loc[p4.r2.idxmin(), 'channel']))]
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout='constrained')
    for ax, (sid, channel) in zip(axes.flat, examples):
        d = pd.read_csv(out / sid / 'reg_predictions.csv.gz')
        d = d.query("scope=='common' and modality=='fusion' and direction=='left' and channel==@channel")
        d = d[d.fold == d.fold.min()].copy()
        d['tick'] = np.rint((d.pc_s - d.start_pc_s) / DT).astype(int)
        series = d.pivot(index='tick', columns='model', values='pred')
        series['EMG'] = d[d.model.eq('M0')].set_index('tick').true
        full = series.reindex(range(series.index.min(), series.index.max() + 1))
        for name, curve in full.items():
            ax.plot(curve.index * DT, curve, label=name, lw=1.5 if name == 'EMG' else 1,
                    color='black' if name == 'EMG' else None, alpha=1 if name == 'EMG' else .8)
        ax.set_title(f'{sid} | CH{channel} | left | held-out round {d.fold.min()}')
        ax.set_xlabel('Seconds from cue')
        ax.set_ylabel('Envelope (mV)')
    axes.flat[0].legend(ncol=3, fontsize=8)
    fig.savefig(out / 'envelopes.png', dpi=180)
    plt.close(fig)


def summarize(out):
    data = pd.read_csv(out / 'baseline/features.csv')
    mapping = data[data.subject.isin(SUBJECTS)][['subject', 'channel', 'muscle']].drop_duplicates()
    mapping['side'] = np.where(mapping.channel <= 8, 'left', 'right')
    mapping['reference'] = mapping.subject.map({'P4': 'P2', 'P5': 'P3'})
    for row in mapping.itertuples():
        prefix = '左' if row.side == 'left' else '右'
        assert row.muscle == prefix + process.MUSCLES[(row.channel - 1) % 8]
    for sid, ref in [('P4', 'P2'), ('P5', 'P3')]:
        assert mapping[mapping.subject.eq(sid)].set_index('channel').muscle.equals(
            mapping[mapping.subject.eq(ref)].set_index('channel').muscle)
    mapping.to_csv(out / 'mapping.csv', index=False)
    data[data.exclude.notna()].to_csv(out / 'exclusions.csv', index=False)
    splits = []
    for s in SUBJECTS:
        for fold in ROUNDS:
            train = set(ROUNDS) - {fold}
            for val in sorted(train):
                inner = train - {val}
                assert not inner & {val, fold}
                splits.append([s, fold, ','.join(map(str, sorted(train))), val, ','.join(map(str, sorted(inner)))])
    pd.DataFrame(splits, columns=['subject', 'outer_test', 'outer_train', 'inner_validation', 'inner_train']).to_csv(out / 'splits.csv', index=False)
    split_rows = []
    for sid in SUBJECTS:
        for outer in ROUNDS:
            outer_train = [r for r in ROUNDS if r != outer]
            for inner in outer_train:
                inner_train = [r for r in outer_train if r != inner]
                assert set(inner_train).isdisjoint([inner, outer])
                split_rows.append([sid, outer, ','.join(map(str, outer_train)), inner,
                                   ','.join(map(str, inner_train))])
    pd.DataFrame(split_rows, columns=['subject', 'outer_test', 'outer_train',
                                      'inner_validation', 'inner_train']).to_csv(out / 'splits.csv', index=False)
    audit = load(out, 'trial_audit.csv')
    assert len(audit) == 80
    audit.to_csv(out / 'trial_audit.csv', index=False)
    coverage = load(out, 'regression_coverage.csv.gz')
    for m in ['imu', 'fusion']:
        coverage[m] = coverage[m].eq(True)
    cv = coverage.groupby(['subject', 'direction', 'fold']).agg(points=('common', 'size'),
                            **{m: (m, 'sum') for m in ['force', 'imu', 'fusion', 'common']})
    cv.to_csv(out / 'coverage.csv')
    load(out, 'native_sources.csv').to_csv(out / 'native_sources.csv', index=False)
    diagnostics = load(out, 'left_diagnostics.csv')
    diagnostics.to_csv(out / 'left_diagnostics.csv', index=False)
    c = load(out, 'class_scores.csv')
    a = c[c.fold.eq('all')]
    p = load(out, 'class_predictions.csv')
    controlled = []
    for (s, t), g in p.groupby(['subject', 'task']):
        cohort = g[g.model.eq('always_observed')][['fold', 'direction']]
        if not len(cohort):
            continue
        matched = g.merge(cohort, on=['fold', 'direction']).query("model in ['always_observed', 'single', 'all', 'bilateral', 'qc_only']")
        controlled.append(class_scores(matched).query("fold=='all'").assign(subject=s))
    control = pd.concat(controlled, ignore_index=True)
    control.to_csv(out / 'classification_matched_complete.csv', index=False)
    paired_ba = c.query("task=='left_rest' and fold!='all' and model in ['single','bilateral']").pivot(
        index=['subject','fold'], columns='model', values='ba')
    fold_change = (paired_ba.bilateral - paired_ba.single).groupby(level='subject').agg(
        better=lambda x: (x > 1e-10).sum(), tied=lambda x: (x.abs() <= 1e-10).sum(),
        worse=lambda x: (x < -1e-10).sum())
    c.to_csv(out / 'class_scores.csv', index=False)
    p.to_csv(out / 'class_predictions.csv', index=False)
    for filename in ['reg_by_direction.csv', 'reg_by_fold.csv', 'reg_pooled.csv']:
        table = load(out, filename).merge(mapping[['subject', 'channel', 'muscle']], on=['subject', 'channel'], validate='many_to_one')
        table.to_csv(out / filename, index=False)
    direction = pd.read_csv(out / 'reg_by_direction.csv').query("scope=='common'")
    pooled = pd.read_csv(out / 'reg_pooled.csv').query("scope=='common'")
    metric = direction.pivot(index=['subject', 'direction', 'channel', 'modality'], columns='model', values='rmse_mV')
    metric['M1_gain'] = metric.instant_tuned ** 2 - metric.M1 ** 2
    metric['M2_gain'] = metric.M1 ** 2 - metric.M2 ** 2
    metric.to_csv(out / 'model_deltas.csv')
    history = (metric.M1_gain > 0).groupby(level=['subject', 'direction']).mean().unstack()
    winners = metric.M1.unstack().idxmin(axis=1).groupby(level=['subject', 'direction']).value_counts().unstack(fill_value=0)
    winners.to_csv(out / 'modality_winners.csv')
    fold = pd.read_csv(out / 'reg_by_fold.csv').query("scope=='common'").pivot(
        index=['subject', 'direction', 'channel', 'modality', 'fold'], columns='model', values='rmse_mV')
    m2_folds = (fold.M2 < fold.M1).groupby(level=['subject', 'fold']).mean().unstack()
    selected = load(out, 'reg_selected.csv').query("scope=='common' and model in ['M1','M2']")
    same_alpha = selected.pivot(index=['subject','modality','fold'], columns='model', values='alpha')
    same_alpha = same_alpha.M1.eq(same_alpha.M2).rename('same_alpha')
    rank_comparison = fold.reset_index().merge(same_alpha.reset_index(), on=['subject','modality','fold'])
    rank_comparison['wins'] = rank_comparison.M2.lt(rank_comparison.M1)
    rank_only = rank_comparison[rank_comparison.same_alpha].groupby('subject').wins.agg(['size','mean'])
    coverage_counts = coverage.groupby('subject')[['force','imu','common']].sum()
    coverage_counts['eligible_grid'] = coverage.groupby('subject').size()
    repeat = load(out, 'onset_repeatability.csv').groupby('subject').delta_r.agg(['count', 'median'])
    onset = load(out, 'onsets.csv').query("direction in ['left','right']").groupby(['subject', 'direction']).onset_s.count().unstack()
    hist = load(out, 'reg_selected.csv').query("model=='M1' and scope=='common'").groupby(['subject', 'window_ms']).size().unstack(fill_value=0)
    cn = audit.groupby('subject').agg(trials=('trial', 'size'), valid_channel_trials=('valid_channels', 'sum'),
                                    complete_trials=('full_channel_trial', 'sum'))
    r = pooled.pivot_table(index=['subject', 'modality'], columns='model', values='r2', aggfunc='median')
    glutes = direction.query("direction=='left' and channel in [1,9] and (modality=='fusion' or subject=='P5')").pivot(
        index=['subject','channel'], columns='model', values='r2')
    rt = pd.read_csv(out / 'P1/realtime_CH1_scores.csv').set_index('model')
    figure_confusion(out, a)
    figure_models(out, pooled, direction)
    figure_envelopes(out, direction)
    baseline = pd.read_csv(out / 'baseline/rq2_channels.csv').pivot_table(index='subject', columns='model', values='r2_oof', aggfunc='median')
    failures = diagnostics[['insufficient','weak_specificity','few_wins','unstable_amp','unstable_shape']].apply(
        lambda col: pd.Series({'failed': col.eq(True).sum(), 'missing': col.isna().sum()})).T
    sections = [
        ('独立复现的历史瞬时 Ridge（四方向合并 R² 中位数）', baseline),
        ('正式试次与 EMG 质控', cn),
        ('左移筛选条件（失败可重叠）', failures),
        ('原生时间点评价覆盖（40 Hz）', coverage_counts),
        ('左移对其余的留轮 balanced accuracy', a.query("task=='left_rest'").pivot(index='subject', columns='model', values='ba')),
        ('双侧组合相对单通道在左移对其余的胜平负轮数', fold_change),
        ('全通道与双侧组合的三个分类任务', a.query("model=='bilateral'").pivot(index='subject', columns='task', values='ba')),
        ('左移对其余的无填补子集（仅使用外层训练始终有效的通道）',
         control.query("task=='left_rest' and model=='always_observed'").set_index('subject')[['n','n_left','ba','macro_f1']]),
        ('负重起始检测次数（每个方向最多 4 次）', onset),
        ('动作起始与提示对齐的配对波形相关变化', repeat),
        ('相同侧移子集的提示对齐和动作对齐分类',
         a.query("model in ['matched_cue','matched_onset']").set_index(['subject','model'])[['n','n_left','ba','macro_f1']]),
        ('模型比较（共同覆盖，合并四方向的逐通道 R² 中位数）', r),
        ('M1 历史窗口入选次数（毫秒）', hist),
        ('M1 优于同特征族瞬时对照的肌肉×模态比例（留出 RMSE）', history),
        ('逐留出轮 M2 优于 M1 的方向×肌肉×模态比例（RMSE）', m2_folds),
        ('M1/M2 岭系数也相同时的低秩胜率（方向×肌肉×模态×折）', rank_only),
        ('左移双侧臀中肌（P1–P4 融合，P5 力板）的留出 R²', glutes),
        ('M1 试次内动态相关和 R² 中位数（共同覆盖）',
         direction.query("model=='M1'").groupby(['subject','modality'])[['within_r','within_r2']].median()),
        ('M1 各人各方向最佳模态的通道数（P5 只有力板）', winners),
        ('P1 左臀中肌因果参考（力板）', rt[['trials','seconds','r2','rmse_mV','pearson','skill','within_r']]),
    ]
    parts = ['# 五人留整轮验证结果', '数据表中的 nan 表示指标无法评估或相应模态缺失。']
    for title, frame in sections:
        parts.extend([f'## {title}', tab(frame)])
    (out / '结果表.md').write_text('\n\n'.join(parts) + '\n')
    print(f'{len(audit)} trial audits, {len(c)} classification scores, {len(direction)} direction-level common scores and 3 figures verified', flush=True)
    for filename in ['confusion.png', 'model_comparison.png', 'envelopes.png']:
        assert plt.imread(out / filename).size > 0


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    summarize(parser.parse_args().output)
