# EMG_IMU 留整轮复算

新版独立于 [2026-12-04 历史输出](output/)。旧结果中的 `M2` 对应 M2-legacy，即逐通道 Ridge 后投影到训练机械预测的 PCA 空间。新版在同一有符号轴输入家族复算此方法，同时拟合 M2-joint。

- [中文版报告](新版报告.md) · [数据结构和发布范围](DATA.md) · [汇总结果和图](output-v2/)
- [配置和模型参数](config.json) · [处理包清单](processed-manifest.json) · [历史报告](报告.md)

## 从授权处理包复算

在仓库根目录使用 Python 3.13。先以授权渠道获得实际 ZIP 或按下一节生成。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r experiments/leave_round_validation/requirements.txt
python experiments/leave_round_validation/processed.py check /absolute/path/emg-processed-v2.zip
bash experiments/leave_round_validation/reproduce_v2.sh /absolute/path/emg-processed-v2.zip /absolute/path/new-output
```

入口会重验数据包、运行因果和训练折隔离测试、逐人分类和回归，并从保存的逐点预测生成分层指标及图。使用新输出目录，原实验结果保留。详细过程见新目录的 `run.log` 与 `summary.log`。可用 `PYTHON=/path/to/python` 指定已装依赖的环境。可用 `reproduce_from_processed.py <bundle> <output> --subjects P1 --ridge-only` 单独运行 P1 Ridge 试跑。

## 从授权原始及上游预处理文件重建

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
cd experiments/leave_round_validation
python baselines.py check
python -u baselines.py rebuild /absolute/path/rebuilt
python baselines.py verify_archive /absolute/path/rebuilt /absolute/path/historical-results
python -u processed.py build /absolute/path/rebuilt /absolute/path/emg-processed-v2.zip
bash reproduce_v2.sh /absolute/path/emg-processed-v2.zip /absolute/path/new-output
```

归档核对为独立可选步骤。SDK 接收时间统计在处理包重建中从原始 P1 记录重新生成，也由旧版完整入口重新生成。处理包复算仅复用存档的因果参考和统计。旧版复算仍可运行 `bash reproduce.sh`，默认写入 `output-v1-recomputed/`。
