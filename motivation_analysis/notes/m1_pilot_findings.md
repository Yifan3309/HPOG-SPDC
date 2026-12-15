# M1 pilot — real OpenWhisk k-sweep (NOT appendix-grade)

日期：2026-10-22
脚本：`scripts/m1_k_sweep.py`
状态：**pilot only**（每格 2 窗口、1 session），只用于设计正式 sweep，不写进论文。

## 1. 协议

- 平台：本机 OpenWhisk standalone，HTTP invoke。
- 轨迹：`sine`，每个 k 用同一 seed（配对）。
- k=0：calibrated history（prior order，0 probe）。
- k>0：random-order prober，每窗花 k 个 probe，选实测最优；每个 probe = `wsk action update` + 1 次 invoke。

## 2. 结果

| 函数 | k | reward | succ | p95 (ms) | probes/win | 说明 |
|---|---:|---:|---:|---:|---:|---|
| encrypt | 0 | 0.456 | 1.00 | 19576 | 0 | 基线 |
| encrypt | 1 | 0.594 | 1.00 | 12385 | 1.0 | 正收益 |
| resnet | 0 | — | — | — | 0 | 本轮未跑 pilot |
| resnet | 1 | 0.466 | **0.50** | 7286 | 1.0 | 一半请求失败 |
| resnet | 2 | 0.556 | **0.50** | 2619 | 2.0 | 仍然一半失败 |
| resnet | 4 | **0.832** | **1.00** | 3601 | 4.0 | 不失败 |

（resnet k=0 的基线在 `results/paper/real_main_paired.json` 为 history `0.851 / succ 1.00`。）

## 3. 关键信号（可能推翻"稠密有害"）

在这套 harness 里，k 越大，prober 实测的候选越多、越不容易把坏配置留给用户：

- resnet k=1/2：succ 0.50；k=4：succ 1.00。
- 也就是说，**"有害"的是低预算的 naive probing，而不是稠密 probing**。
- 稠密的代价更可能体现在 **probe 成本（价格）**，而不是 A/S 质量。

这与仿真的 `q0` 单调上升一致（M0：k*_q0=8）。

## 4. 对正式 sweep 的影响

- 正式 sweep 必须同时报 `R_user(k)` 与 `R_net(k)`，不能只报 reward。
- 若全量数据确认 k=4 安全：
  - H1 改写为"naive 低预算 probe 不安全；稠密 probe 只是贵"；
  - 论文表述从"dense probing is harmful"改为"naive probing is unsafe; dense probing is wasteful"；
  - 价格（H5）从加分项变成主机制之一。
- 若全量数据显示 k=4 在别的函数上反而更差（例如冷启动/切换惩罚），再保留"稠密有害"。

## 5. 注意

- pilot 只有 2 个窗口、1 个 session，差异可能是噪声；不要据此下结论。
- 正式结果看 `results/m1_k_sweep_full2.*`（3 sessions × 8 windows）。
