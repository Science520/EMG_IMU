# PROJECT.md

## 2026-11-24 · RQ1 重心转移肌电分析

- 建立 code/process.py、code/rq1.py 和复算说明。核对 SDK 校准、时钟锚点及真实提示边界，排除 120813 中止记录。
- results 保存 64 个会话通道的频谱与质控、832 条通道试次记录、704 条有效包络、方向性和重复性表、四幅 PNG/PDF 图。
- 双侧比目鱼肌在 P1/P2、双侧腓肠肌在 P2/P3 满足前移方向的探索性筛选条件。主指标、范围及限制见 results/RQ1.md。

## 2026-12-02 · 新增两人及 RQ2 首版
- 扩展 process.py、rq1.py 至五人，1165/1280 个正式通道试次可用，更新图表与 RQ1.md。
- 新增 mechanics.py、rq2.py 和 pair_figure.py，清洗 35 个 DOT 文件，用力板跺脚估计 P4 时差，保存逐试次 EMG 配对表和留整轮三路 Ridge 基线。P5 缺有效 IMU，只评估力板。报告见 results/RQ2.md。
