# EMG_IMU 留整轮验证

在 EMG_IMU 目录复算，使用 Python 3.13 和 [requirements.txt](requirements.txt) 中的版本。回归和分类使用 NumPy、SciPy 和 scikit-learn，统计表使用 pandas，静态科学图使用 Matplotlib。随机种子为 17。运行使用 CPU。

```bash
python -m pip install -r experiments/leave_round_validation/requirements.txt
bash experiments/leave_round_validation/reproduce.sh
```

有现成环境时可用 `PYTHON=/path/to/python bash experiments/leave_round_validation/reproduce.sh`。脚本默认写入本目录的 `output/`，也可接受一个绝对路径作为输出目录。各阶段日志分别为 `baselines.log`、`pilot.log`、`group.log` 和 `summary.log`。分阶段运行时，`baselines.py <输出目录>/baseline` 先重建历史基线，再运行 `run.py <输出目录> P1`、`run.py <输出目录> P2 P3 P4 P5` 和 `summarize.py <输出目录>`。

- [中文报告](报告.md) 说明设计、结论与限制。[结果表](output/结果表.md) 由程序生成。
- [配置](config.json) 固定时钟偏移、候选历史窗、滞后步长、正则化、秩和随机种子。
- [试次审计](output/trial_audit.csv)、[肌肉映射](output/mapping.csv)、[排除清单](output/exclusions.csv)、[原生机械源](output/native_sources.csv) 和 [时点覆盖](output/coverage.csv) 保存数据口径。
- [整轮划分](output/splits.csv) 保存外层及内层轮次。各参与者目录的 `single_selection.csv` 和 `reg_inner_scores.csv` 保存训练折打分，`reg_selected.csv` 记录所选参数和尺寸。
- [逐试次分类预测](output/class_predictions.csv)、[分类成绩和混淆矩阵](output/class_scores.csv) 以及 [相同无填补子集的对照](output/classification_matched_complete.csv) 保存 Q1 结果。每人目录另有起始检测状态及配对重复性。
- 各参与者目录的 `reg_predictions.csv.gz` 保存逐时点回归预测，含方向、肌肉通道、留出轮、主机相对秒、参照包络、预测包络及训练均值。共用点与模态自身点分别用 `common` 和 `own` 标识。[逐人×方向×肌肉成绩](output/reg_by_direction.csv)、[单折](output/reg_by_fold.csv) 和 [方向合并](output/reg_pooled.csv) 为汇总结果。
- [混淆矩阵图](output/confusion.png)、[模型比较图](output/model_comparison.png) 和 [留出包络图](output/envelopes.png) 可独立使用。P1 另有 `realtime_CH1.csv.gz`、评分和 SDK 接收时间统计。
