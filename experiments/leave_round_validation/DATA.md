# 数据依赖与复算入口

## A. 原始输入

原始采集由组内授权渠道提供。保持以下目录层级，也可将经授权的同结构目录链接到工作树。预检查会报告具体缺失路径。

- `EMG/*-<会话号>-*/native/emg/chunks/*.npz` 及同会话的 `events.jsonl`、`trials.csv`、`session.json`、`streams.json`、`calibration/emg_sdk_metadata.json`。六份记录包括五名正式参与者和一份 P3 中止记录。
- `IMU/20261125*/*/*.csv` 为 11 月 25 日 DOT 原始导出。P4 使用 103954 组五台设备，P5 只有有效力板。
- P1、P2、P3 的 DOT 和 PC 原始采集在对应 `IMU/*1028*/inputs/`、`IMU/*1111*/inputs/` 交付包。其自带脚本 `code/run_all.py`、`code/run_week2.py` 生成下列上游中间文件。请在授权交付包的副本中执行其说明，以保存现有结果。这里使用交付包确定的暂定行为对齐。

## B. 中间产物

- P1–P3 的上游 `results/native*.gz`，具体模式见 [预检查](baselines.py) 和 [配置](config.json)。历史瞬时 RQ2 重建还读取上游 `mechanical_force*.gz`、`force_imu_S*.gz`、`force_imu_C*.gz`。
- 本实验的 `rebuild` 生成 ADC 质控、试次特征、101 点包络、暂定时间配对表和历史训练评分。生成目录可独立于仓库的 `results/`。
- `emg-processed-v2.zip` 为最小模型输入包。包含 80 个提示动作的特征、质量标记、去标识 mV 包络、机械原生时间片段、P1 因果参考和 SDK 接收时间统计。剔除姓名、MAC、日历时间、原始 ADC、电极采集配置和原会话元数据。数据仍可能具有再识别风险。公开范围尚未获得可核实授权，包只在本地授权工作区保存。清单格式见 [此次实际清单](processed-manifest.json)。
- `manifest.json` 记录每个 ZIP 成员的相对路径、字节数、SHA-256、用途及来源。`processed.py check` 核对完整成员集合和所有内容哈希。独立的 `*.sha256` 用于校验 ZIP 本身。此次使用仅绑定本机的 HTTP 传输测试，下载副本字节级匹配，且在缺少原始数据、历史归档的目录复算。可从授权工作区使用真实 ZIP，本仓库当前没有公开下载地址。

## C. 历史归档

历史 `results/` 中的特征、质控、配对、原 RQ1/RQ2 指标可用来逐行核对。缺失历史归档时，`verify_archive` 会列出跳过项，`rebuild` 与处理包复算均可独立运行。旧留轮试验的发布输出保留在 [output/](output/)；旧输出 `M2` 在本文统一称为 M2-legacy。

## D. 输出

`reproduce_v2.sh` 写入独立结果目录。每个参与者下有折内搜索分数、所选窗口与特征数、M2-joint 的两次初始化优化记录、逐点 raw/nonnegative 双预测、分类结果和分组指标。总目录生成跨人对照、非负化分析及图表。分方向、肌肉、模态、模型及折的指标由保存的预测文件重读计算。庞大的逐点结果和真实包络图留在授权工作区，审阅使用汇总表与派生统计图。

## 数据字典

| 文件或字段 | 含义、单位与时间基准 |
| --- | --- |
| `features.csv` | `subject` 为 P1–P5，`trial` 为整轮 1–4；`direction` 是提示方向。两个历史字段名 `start_host_s,end_host_s` 在处理包内只表示 PC 会话相对秒。平均和峰值为 mV，`iemg_mV_s` 为 mV·s，`peak_s` 为提示后秒。`exclude` 为空表示有效。 |
| `profiles.csv` | 有效通道动作的 101 点包络，单位 mV。双向零相位处理使用未来 EMG，101 点为试次比例；机械历史在真实秒上建立。缺失通道整条保持缺失。 |
| `repeatability.csv,selectivity.csv` | 原 Q1 的方向数、幅值 mV、CV、相关系数、首选/次选比、胜出轮数及候选标记。 |
| `P*_mechanics.npz` | `t0,x0` 是 PC 相对秒和左、右垂直力 N。其余 `t1..t5,x1..x5` 为经固定行为偏移映射后的 DOT 原生观测，列顺序 Acc_X/Y/Z、Gyr_X/Y/Z；包内设备序为配置匹配文件的排序。P5 只含 `t0,x0`。无效样本为 NaN。 |
| `causal_CH1.csv` | P1 CH1 因果 EMG 参考 mV 与真实可用的力板列 `x0..x5`（当前、125、250 ms 各左/右 N）。`pc_s` 为相对主机时钟秒。 |
| `realtime_CH1_receipt_timing.csv` | SDK 收包时钟映射值减拟合采样时刻的统计量，毫秒。用原生入口实际重新估计，处理包复算保留该统计。 |
| 预测文件 | `pc_s,start_pc_s,end_pc_s` 为会话相对秒，`true,pred,nonnegative,mean_train` 为 mV；`fold` 为留出轮。`common` 是共同覆盖，`own` 仅在模态自身覆盖与共同覆盖有差异时额外报告。 |

EMG 约 2,048 Hz，SDK 批收包和索引拟合到 PC 时钟。力板约 50 Hz。DOT 约 60 Hz，`SampleTimeFine` 处理回绕后应用既定行为偏移 −24.99、−10.16、+120.88、−67.84 秒。加速度按 m/s²，角速度保留 DOT 导出标度，模型不做单位转换。原始轴为设备坐标。P1–P3 有躯干、左右大腿和小腿的佩戴记录，P4 未独立确认当日安装点。硬件时钟精度未校准。

通道 CH1–8 左侧、CH9–16 右侧，每侧按臀中肌、股直肌、股外侧肌、股内侧肌、股二头肌、胫骨前肌、腓肠肌、比目鱼肌排序。P4 沿用 P2，P5 沿用 P3。双侧垂直力可构造总力和负重比例，采集未提供完整 COP。
