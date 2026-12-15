# M1 Findings — real OpenWhisk k-sweep (appendix-grade)

日期：2026-10-22
脚本：`scripts/m1_k_sweep.py` + `scripts/m1_combine.py`
数据：`results/m1_k_sweep_dense4r.jsonl`, `results/m1_combined.json`
图：`figures/fig_k_curve_real.*`

## 1. 协议

- 真机 OpenWhisk standalone，HTTP invoke。
- k=0（calibrated history）与 k=1（random-order prober）复用冻结主实验
  `results/realtime/ow_c_*_sine.json`（3 sessions，seeds 0/1/2，probe_budget=1）。
- k=4（dense）本轮新跑，同样 3 sessions × 8 窗。
- 配对：(function, session, window)，轨迹 `n`/`arrivals` 完全一致（`trajectory_match=True`）。
- 每格 24 个 policy-window。

## 2. 主表（均值，配对 vs k=0）

| 函数 | k | reward | ΔR vs k=0 | 95% CI (window) | 95% CI (session) | succ | Δsucc | p95 (ms) | probes/win | λ\* |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| encrypt | 0 | 0.550 | — | — | — | 1.00 | — | — | 0 | — |
| encrypt | 1 | 0.657 | +0.107 | [+0.069, +0.144] | [+0.100, +0.111] | 1.00 | 0 | — | 1.0 | 0.107 |
| encrypt | 4 | **0.715** | **+0.165** | [+0.135, +0.197] | [+0.158, +0.169] | 1.00 | 0 | 5227 | 4.0 | **0.041** |
| matmul | 0 | 0.470 | — | — | — | 1.00 | — | — | 0 | — |
| matmul | 1 | 0.437 | −0.033 | [−0.069, +0.0004] | [−0.042, −0.023] | 0.71 | −0.287 | — | 1.0 | <0 |
| matmul | 4 | **0.516** | **+0.047** | [+0.011, +0.083] | [+0.031, +0.057] | 0.98 | −0.018 | 8958 | 4.0 | **0.012** |
| resnet | 0 | **0.851** | — | — | — | 1.00 | — | — | 0 | — |
| resnet | 1 | 0.501 | −0.349 | [−0.449, −0.251] | [−0.372, −0.319] | 0.50 | −0.500 | — | 1.0 | <0 |
| resnet | 4 | 0.706 | −0.144 | [−0.221, −0.078] | [−0.164, −0.132] | 0.88 | −0.125 | 5052 | 4.0 | <0 |

`λ* = ΔR / probes_per_window`，单位是 reward/probe；越界行为负值。

## 3. 结论

### 3.1 "稠密有害"不成立；"naive 低预算有害"成立

- k=4 在三个函数上都**优于 k=1**：encrypt +0.058、matmul +0.079、resnet +0.205。
- k=1 的伤害主要在 availability：matmul succ 0.71、resnet succ 0.50；
  k=4 把它拉回 0.98 / 0.88。
- 机制：k=1 只测一个随机配置，测到坏配置时没有备选；k=4 有 4 个候选，更容易选到可用配置。

### 3.2 校准仍然是 OOM-prone 函数的默认

- resnet：k=0 的 0.851 仍显著高于 k=4 的 0.706（CI 不跨 0）。
- matmul：k=4 的 +0.047 虽显著，但 succ 仍从 1.00 掉到 0.98，且 λ\*=0.012。
- encrypt：k=4 最好，但 λ\*=0.041，价格一高就会被 k=1 反超。

### 3.3 最优 k 随价格移动（本结果的核心）

注意区分两个阈值：
- `λ*_hist = ΔR_k / p_k`：该策略相对 k=0 的 break-even（主表最后一列）。
- `λ*_dense = (R4 - R1) / (p4 - p1)`：稠密相对稀疏的 break-even。
  取**上包络**才是最优 k。

| 函数 | λ*_dense | λ*_hist(k=1) | 最优 k |
|---|---:|---:|---|
| encrypt | (0.715−0.657)/3 = **0.019** | 0.107 | λ<0.019: k=4；0.019–0.107: k=1；>0.107: k=0 |
| matmul | (0.516−0.437)/3 = 0.026（k=1 本身低于 k=0，无效） | <0 | λ<0.012: k=4；>0.012: k=0 |
| resnet | (0.706−0.501)/3 = 0.068（两者都低于 k=0，无效） | <0 | 所有 λ≥0: k=0 |

**读法**：加密是唯一"低价格下值得稠密"的函数；matmul 的稠密窗口很窄（λ<0.012）；
resnet 无论价格多低都不该 probe。

这正好是论文的论点：**先校准（k=0 是安全默认），再根据 prior 误差和 probe 价格决定是否/采多少**。
"稀疏"本身不是美德：k=1 在 matmul/resnet 上不安全；"稠密"也不是罪：k=4 在 encrypt 上最好。

## 4. 对论文措辞的影响

- 删除"dense probing is harmful"这类表述。
- 改为：
  - naive/low-budget probing is unsafe when the prior is wrong（A 项伤害）；
  - dense probing recovers quality but costs linearly and can still lose to calibration on OOM-prone functions；
  - the optimal budget moves 4 → 1 → 0 as the probe price rises.
- Contribution C2 的表述从"probing is conditional"升级为
  "the optimal probe budget is a function of prior error and probe price"。
- H1/H2 的判据相应改写（见 `PLAN.md` §2）。

## 5. 限制

- 3 个函数、1 台主机、24 窗/格；CI 已给，但外推仍弱。
- k 网格只有 {0,1,4}，没有 2；不能画完整曲线。
- λ 是 reward 单位，尚未由 M3 的实测价格标定；当前只说明"阈值在 0.01–0.11 量级"。
- resnet k=4 仍有 0.88 succ；不是"安全"，只是"比 k=1 安全"。

## 6. M2 — 失败解剖（零新运行）

来源：`results/m2_failures.json`（从 dense k=4 的逐窗日志提取）。

| 函数 / k | 失败窗口 | 失败请求 | 失败时 mem | 标定 RSS | 判定 |
|---|---|---:|---:|---:|---|
| resnet k=1 | 12 整窗 | ~353 | 128 / 256 MB | ~332–336 MB | **OOM** |
| resnet k=4 | 3 整窗 | 95 | 128 MB | ~338 MB | **OOM** |
| matmul k=1 | 6 整窗 + 3 部分 | ~187 | 128 MB（整窗） | ~244 MB | **OOM** |
| matmul k=4 | 0 整窗 + 3 部分 | 14 | 256 MB | 87.7 MB | 非 OOM；更像瞬时/过载，待日志确认 |

probe 失败同样是 OOM：resnet 63/96（128/256 MB），matmul 27/96（128 MB），
两者失败 probe 的 mem 全部低于标定 RSS。

resnet 的 3 个失败窗口全部发生在 128 MB；有一次 4 个 probe 全部失败，
`RealSPDC` 回退到随机配置，正好选中 128 MB，导致整窗用户请求失败。
这解释了"稠密也不绝对安全"的边界：**当所有 probe 都失败时，回退本身是风险**。

## 7. M3 — probe 价格的两个口径（零新运行）

来源：`results/m3_price.json`（dense k=4 的 96 次 probe/函数）。

| 函数 | deploy API p50 | invoke wall p50 / p95 | 单次 probe 总计 p50 | λ_time（上界） |
|---|---:|---:|---:|---:|
| encrypt | 34 ms | 6.13 s / 19.8 s | 6.16 s | 1.23 |
| matmul | 35 ms | 5.57 s / 16.9 s | 5.61 s | 1.12 |
| resnet | 34 ms | 8.01 s / 13.6 s | 8.04 s | 1.61 |

**关键区分**：probe 的价格取决于它是否占用用户窗口。

- **并发 probe**（独立 sandbox，只付配置变更）：`λ_deploy ≈ 34ms/5s ≈ 0.007`。
  低于 encrypt 的 k=4 阈值（0.019）和 matmul 的阈值（0.012）→ k*=4（resnet 仍 0）。
- **阻塞 probe**（占用窗口/同步等待）：`λ_blocking ≈ 1.1–1.6`。
  高于所有阈值（最大 0.107）→ k*=0。

所以"probe 贵不贵"不是单一标量，而是**部署形态**的函数。这正好解释了为什么
论文里没有一个通用阈值：`λ` 本身随平台/调用方式变化。

## 8. 附录可用性

- M1 主表 + `fig_k_curve_real` + `fig_price_kstar`：真机，可进附录。
- M2 的 resnet OOM：真机，可进附录。
- M3 的价格：真机，但只是 wall-time 上界；reward 单位的 λ 由 k 曲线给出阈值，
  不需要把 wall-time 硬换算。
