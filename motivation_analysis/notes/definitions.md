# 术语、单位与公式

## 1. 基本对象

| 名称 | 定义 | 来源 |
|---|---|---|
| probe | 改配置（deploy / UpdateFunctionConfiguration）+ 至少一次 invoke | `code/realtime/ow_policy_eval.py:778-792` |
| 窗口 | 5 s | `code/faasenv/env.py:26` |
| policy-window | 一个策略在一个窗口上的评估单位 | `03_problem.tex:106` |
| dense | $k \ge 4$ probes/窗（仿真）；48/窗（oracle） | `PLAN.md` |
| naive | 1 probe/窗（真机 random-order） | `08_probing.tex:15-22` |

## 2. reward 与分量

`03_problem.tex:60-66`：

```
R = 0.35 L + 0.25 C + 0.10 S + 0.30 A
```

- `A` = success rate（可用性），**精确可测**。
- `L = 1 - min(mean_lat / lat_ref, 1)`，**精确可测**（需 `lat_ref`）。
- `S` = SLA indicator = 1 iff `p95 < lat_ref` 且 `succ > 0.5`（`reward_of`）。
- `C = 1 - min(cost_per_req / 1e-4, 1)`，`cost_per_req = cost_usd(cfg, latency)/n_req`。
- 真机 reward **不含** probe/deployment 罚价（`03_problem.tex:80-90`）。

`lat_ref = max(3000, 2.5 * service_ms(fp, ref_cfg, n_hi))`，
`ref_cfg = (core=4, mem_mb=512, timeout_s=900)`（`ow_policy_eval.py:739-741`）。

## 3. 探测代价的两个口径

### 3.1 质量伤害（无价格）

```
m_q(k) = R_user(k) - R_user(k+1)
       = 0.35 ΔL + 0.25 ΔC + 0.10 ΔS + 0.30 ΔA
```

其中 `R_user` 只统计用户请求。**这是"稠密 probe 不安全"的证据口径**。

### 3.2 价格（可选）

- `λ_time = probe 墙钟 / 5000 ms`：上界，仅 sanity check。
  现有真机 `~8.2 s/probe` 含 `wsk` CLI 开销，是上界（`code/realtime/owbench.py:76-84`）。
- `λ_$`：Lambda 式 GB·s（`code/faasenv/service_model.py:169-174`）。
- reward 单位的 `λ`：只能用**配对注入**测，
  `λ = R_user(no probe) - R_user(with one probe)`，同函数、同 session、同到达序列。

### 3.3 净收益与 k*

```
R_net(k) = R_user(k) - λ·k
k*_user  = argmax_k R_user(k)
k*_net   = argmax_k R_net(k)
```

两个都报。`k*_user` 支持"不安全"，`k*_net` 支持"不划算"。

## 4. break-even（与论文 Eq. 1 对齐）

```
λ* = (q0_policy - q0_history) / probes_per_window
```

`q0` = quality（四分量加权和），即把 probe 罚价加回后的净质量
（`run_sim_probe_matrix.py:211-216`）。

- 仿真 std：trigger `λ*=0.0115`，rule b4 `0.00042`，BO b8 `0.0022`，oracle `0.00083`。
- 仿真 bias：trigger `λ*=0.0485`（prior 低估 2×）。
- 仿真 r4：trigger `λ*=0.0038`。
- 仿真价格 `0.01`。

**陷阱**：仿真里 k=8 的 reward 下降 ≈ 4×0.01 的罚价，而 `q0` 仍单调上升
（b4 `0.5751` → b8 `0.5765`）。所以不能用仿真 reward 曲线证明"稠密有害"。

## 5. 拒绝的度量

- 不用 `mean_lat` 单独当 SLO：论文只记录均值，p95 缺失（`10_discussion.tex:57-58`）。
- 不用 `8.2 s / 5 s` 直接当 `λ`：量纲不同。
- 不用 45 维 HPOG / 原 `0.679` 数字（历史遗留，已禁用）。
