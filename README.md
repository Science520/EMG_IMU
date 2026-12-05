# 四方向重心转移 EMG 分析

## 留整轮扩展与复算

新版采用有符号设备轴、模长两种表征分别比较当前和历史输入，并比较独立 Ridge、旧 PCA 投影和联合低秩模型。参见[运行入口](experiments/leave_round_validation/README.md)、[数据说明及公开范围](experiments/leave_round_validation/DATA.md)和[新版中文报告](experiments/leave_round_validation/新版报告.md)。

在 EMG_IMU 目录运行以下命令，输出存于 results。Python 需要 NumPy、SciPy、pandas、Matplotlib。process.py 面向本批 Z2N-K41 原生单段数据；新增设备或多段重连记录时应重新核对校准和时钟。

```bash
python -u code/process.py > results/process.log 2>&1
python -u code/rq1.py > results/rq1.log 2>&1
```

## 时序与试次

按 metadata.md 建立双侧八块肌肉映射。P1、P2、P3 分别对应 112801、113314、121156。120813 属于 P3 的脱落中止记录，保留质控。native/emg/chunks 的 tag、index、adc、rx_ns 对应通道、段内逐通道样本序号、计数、SDK 批接收时间。依原厂逐通道 baseline 与 gain 转 mV。以 streams.json 的 SDK 时钟锚点换算到主机时间，对各块尾样本序号和换算后的接收时刻线性拟合，保留残差及估计采样率。接收延迟和屏幕提示至实际动作的延迟仍会影响峰值时间。

events.jsonl 的 phase_start 和正常 phase_end 用 trial 与 phase_index 配对，再与 trials.csv 的阶段、标签、实际提示时刻核对。仅取四个 shift 阶段，保持、回中、踏步和迈步另有生理含义。用于滤波的左右各 0.5 秒上下文在提取指标前切除。

## 参数与质量指标

原厂配置的滤波器索引缺少 Hz 映射。每会话每通道用完整两秒窗的 Hann 周期图，逐频点取跨窗中位数。低于 20 Hz 或高于 min(450 Hz, 0.45 × 实测采样率) 的功率各自超过总功率 5% 时才加入相应四阶 Butterworth 高通或低通。工频中心 ±1 Hz 的平均谱密度比两侧 3–8 Hz 的参考频带高至少 8 dB，且该窄带至少占总功率 1%，才增加 50 Hz 陷波（Q=30）。这些阈值是本分析的选参规则，不能反推硬件通带。中位数去偏后进行双向零相位滤波，全波整流，用二阶 5 Hz 双向低通提取非负包络。每次动作约 3 秒，另算 75 ms 滑动 RMS 核对活动时程。

quality.csv 保存整段的样本缺失、24 位 ADC 触轨、最长恒值段及滤波决策。features.csv 每行是一个通道的一次提示，含主机边界、排除原因、平均/峰值包络、峰时、RMS、积分肌电和波形核对指标。动作及其滤波上下文缺失、触轨、连续恒值 ≥50 ms，或相邻差分超过 12 个稳健标准差的比例 >1%，均排除。此处的平直和尖峰规则只能筛查部分电极接触异常。缺失保留为空。无 MVC 记录，幅值保留 mV；图 3 的颜色是同一人同一通道各方向中位数相对四方向均值的 log2 比值。

## 统计与图形

profiles.csv.gz 存放有效试次的 101 点时间归一包络；纵轴仍为 mV。repeatability.csv 给出同方向有效重复数、平均包络幅值的跨试次 CV 与试次波形两两 Pearson 相关的中位数。selectivity.csv 比较四个方向的试次中位幅值，统计同轮中首选方向单独胜出的次数。四方向各至少有三次有效重复才参与筛选。候选须同时满足首选/次选 ≥1.25、至少三轮胜出、首选方向 CV ≤0.30 与相关中位数 ≥0.50。固定的方向顺序可能混入顺序效应。指标反映提示锁定的重复性，单人候选需独立数据验证。

图 1 是预先指定的 P1 第一轮左移 CH1；图 2 给出 P1 的 16 通道，各图独立幅值刻度；图 3 和图 4 均按三人分开。缩写 GMed、RF、VL、VM、BF、TA、Gastroc、Sol 依次对应臀中肌、股直肌、股外侧肌、股内侧肌、股二头肌、胫骨前肌、腓肠肌、比目鱼肌。L/R 分别为左侧和右侧。

## 2026-12-02 五人版本

P4、P5 对应 20261125-104117、113654，通道映射沿用 metadata.md。重跑上面两个命令后执行以下步骤（另需 scikit-learn）。P1–P3 使用项目内既有 IMU/results 配对产物；P4 使用新增 DOT CSV 行为对齐；P5 仅有力板覆盖。图 3、4 已扩展为五人。最新报告为 results/RQ1.md、results/RQ2.md。

```bash
OPENBLAS_NUM_THREADS=1 python -u code/mechanics.py >results/mechanics.log 2>&1
OPENBLAS_NUM_THREADS=1 python -u code/rq2.py >results/rq2.log 2>&1
python code/pair_figure.py >results/pair_figure.log 2>&1
```
