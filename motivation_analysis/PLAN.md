# Motivation Analysis — Plan

目录：`motivation_analysis/`（仓库根目录，纳入 git）。
用途：回答"为什么需要本论文的方法"，并为论文提供可复现的动机证据。
所有新脚本、新数据、新图只写本目录；不改 `results/` 的冻结文件，不改 `paper_workspace/` 直到写作阶段。

## 0. 一句话目标

证明 probe 的边际代价（质量伤害 + 资源价格）随 probe 次数 $k$ 的变化会**超过**其边际收益，
且最优预算 $k^*$ 不是常数：校准后多数函数 $k^*=0$，少数函数 $k^*>0$，
且方向可由 prior 的误差结构（$t_1$ 偏差、RSS 偏差）预测。

价格允许显著，但不预设：**质量伤害（A/S）与价格（$\lambda$）谁显著就报谁，两个都报更好**。

> 证据等级（2026-10-22 定）：**仿真只作预研究/假设生成；能进论文附录的证据必须来自真机 OpenWhisk。**
> 仿真工作流（M5）只用于设计真机链，不单独作为结论。
若只有价格显著，结论退为"稠密 probe 是**贵**"；若质量伤害显著，结论是"稠密 probe **不安全**"。

## 1. 术语与单位（先定死）

- **probe** = 改配置（OpenWhisk `wsk action update` / Lambda `UpdateFunctionConfiguration`）+ 至少一次 invoke。
- **窗口** = 5 s（`code/faasenv/env.py:26`）。
- **用户侧质量**：`R_user = 0.35 L + 0.25 C + 0.10 S + 0.30 A`（`paper_workspace/paper/sections/03_problem.tex:60-66`），
  只统计用户请求，不含 probe 自身惩罚。
- **单次 probe 的边际质量伤害**：`m_q(k) = R_user(k) - R_user(k+1)`，
  分解为 `ΔL, ΔC, ΔS, ΔA`。
- **单次 probe 的价格**：
  - `λ_time` = probe 墙钟 / 窗口长度（上界口径，仅作 sanity check）；
  - `λ_$` = 额外调用 + 配置变更的美元成本；
  - `λ` 的 reward 单位只能由配对注入得到（见 M1），不能由墙钟直接换算。
- **净收益**：`R_net(k) = R_user(k) - λ·k`。
- **k\***：`argmax_k R_user(k)`（无价格口径）与 `argmax_k R_net(k)`（含价格口径），两者都报。
- **dense**：$k \ge 4$ / 窗（仿真）或 48 / 窗（oracle）；**naive** = 1 / 窗（真机 random-order）。
- **k\*=0 判定**：k=0 与最佳 k 的配对差 CI 跨 0，或最佳 k 增益 < 0.005 reward。

## 2. 假设与证伪

| ID | 假设 | 支持判据 | 证伪 |
|---|---|---|---|
| H1 | **naive 低预算** probe 被支配 | k=1 vs k=0 在 ≥2/3 函数上 ΔR<0 且 CI 排除 0 | 多数函数 k=1 不差 |
| H1b | **稠密不劣于稀疏** | R(k=4) − R(k=1) > 0，CI 排除 0 | 稠密 ≤ 稀疏 |
| H2 | 低预算伤害主要来自 A | `ΔA` 解释 ≥50% 的 k=1 降幅 | 只能靠 $\lambda$ 解释 |
| H3 | **最优 k 随价格移动** | 上包络 k\*(λ) 在 λ 上单调不增，且出现 4→1→0 | k\* 不随 λ 变 |
| H4 | k\* 可由 prior 误差预测 | $t_1$ 误差 → 收益方向；RSS 误差 → 失败/安全方向 | 方向不一致或 CI 跨 0 |
| H5 | 价格显著（可选） | 实测 $\lambda$ 横跨 $\lambda^*$，符号翻转 | $\lambda \ll \lambda^*$ 或 $\lambda \gg \lambda^*$ |
| H6 | 工作流层面放大 | 稠密 probe 使端到端 SLO/成功率下降，且失败可归因到单阶段 | 工作流层面无差异 |

H1–H4 是主结论；H5 加分；H6 是把"函数级结论"提升到"系统级结论"的关键。

## 3. Prior work 定位（避免撞车）

- COSE：~5 样本，15 样本内 95% 收敛 → **稀疏已是 prior art**。
- Parrotfish：cost-aware sampling，探索成本降 1.81–9.96× → 优化"采多少/怎么采"。
- Sizeless：zero-probe，单点被动监控。
- **安全差异点**：以上都不把 **probe 失败的外部性**（OOM/失败请求转嫁给用户）计入代价
  （见 `web_search/notes/literature_review.md:98-100`）。
- 禁止表述："prior work 忽略测量成本"——COSE/Parrotfish 明确优化它。

## 4. 已有证据（M0 先重放，不花云成本）

数据源：

- `results/paper/real_main_paired.json`（真机 960 policy-windows，5 函数 × 8 策略 × 8 窗 × 3 session）
- `results/sim/probe_matrix_summary.json` + `probe_matrix_rows.json`（budget 0/1/2/4/8 + oracle 48）
- `results/realtime/ow_c_*_sine.json`（逐窗真实记录）
- `results/realtime/ow_c_*_forceprobe.json`（probe 墙钟）
- `results/eval/rl_probe_k4.json`, `results/eval/rl_probe_k8.json`

已见现象（待 M0 正式分解）：

- resnet：random probe `R=0.5013, succ=0.500` vs history `0.8506 / 1.000` → −0.349，**A 项伤害**。
- matmul：`0.4367 / 0.713` vs `0.4698 / 1.000` → −0.033，A 项。
- encrypt：`0.6573` vs `0.5502` → +0.107，唯一正收益。
- 仿真 k=8 `reward 0.4965 < k=4 0.5351`，但 `q0 0.5765 > 0.5751`：
  **下降几乎全来自 0.01 罚价，不能当 H1 证据**（`run_sim_probe_matrix.py` 文件头已注明）。
- oracle 48/w：`reward 0.1333` vs history `0.5734`，`q0 0.6133`。

### M0 已复核（2026-10-22，见 `notes/m0_findings.md`）

- 真机 k=1 vs k=0：4/5 函数为负，均值 −0.0633；A+L 解释 73.8% 的负向降幅；
  resnet `succ=0.500`、matmul `succ=0.713`。
- 仿真 `q0` 在 std/bias/r4 都单调升到 k=8（`k*_q0=8`）：
  **零价格下稠密不"有害"**；k=8 的 reward 下降是 0.01 罚价。
- 现有 probe 墙钟中位数 8.315 s（含 `wsk` CLI，上界），不能换算成 reward 单位 λ。
- 因此 H1/H2 由真机 A/L 证据承担；H3 只是 provisional（网格只有 {0,1}）；
  价格机制留给 M3。

## 5. 函数与工作流选择（"尽可能有说服力"）

### 5.1 现有 5 函数的 regime 覆盖

| 函数 | $t_1$ ratio | RSS ratio | 角色 |
|---|---|---|---|
| matmul | 1.39 | 0.92 | 近校准控制 |
| face | 2.08 | 1.42 | 饱和 |
| sebs | 0.19 | 2.18 | prior 高估 |
| encrypt | 6.95 | 0.64 | prior 低估 + 失败便宜 |
| resnet | 14.14 | 3.85 | prior 低估 + OOM |

### 5.2 扩展选择流程（不加名字，先定规则）

从 `code/targets.py` 的可运行公开池（functionbench 9 + sebs 5 + xfbench 19 = 33）中：

1. 用现有 prior 预测每个函数在 $n_{\mathrm{ref}}$ 的 $t_1$ 与 RSS，计算 `log(prior/calibrated)`；
2. 按二维误差空间分四象限，每象限选 1 个，且满足：
   - 至少 1 个 init 时间 > 100 ms（冷启动重的）；
   - 至少 1 个内存 < 128 MB（probe 便宜、失败代价低的）；
   - 至少 1 个 OOM 或 timeout 风险高的；
   - 排除依赖网络/外部 DB 的目标（OpenWhisk standalone 不可控）。
3. **AWS 可移植性是硬约束**（用户要求）：
   - 单文件 handler + 纯 Python / NumPy / Pillow / PyCryptodome 级别依赖；
   - zip 解压后 < 250 MB（最好 < 50 MB），不需要 GPU、VPC、S3、数据库或外网；
   - 冷启动不依赖厂商特性（不用 SnapStart / Provisioned Concurrency 作为主条件）。
   - 优先候选：`py_loop`、`py_sort`、`np_dot`、`np_einsum`（FUNCS 已有真机 action，且 AWS 打包最简单）；
     公开池里优先 `pyaes`、`float_operation`、`dynamic_html`、`thumbnailer`、`compression`。
4. 对入选函数跑 `code/measure/run_opsweep.py` 标定（3–4 个 $n$ 档 × cores 1/2/4），
   写回**本目录**的 `results/profiles_extra.json`，不覆盖 `dataset/calib/profiles.json`。
4. 扩展函数只在 M1 的真机 k-sweep 中使用；论文主表仍用原 5 函数，扩展集作为稳健性。

目标：函数集从 5 扩到 **8–9**，覆盖四个象限 + 冷启动重 + 失败风险高。

### 5.3 工作流（M5）

- **仿真工作流**（零成本，先用）：`code/sim/run_supply.py:WORKFLOWS` 已有 5 条 3–4 阶段工作流；
  复用 `results/sim/table_T4.json` 的口径，把每阶段 probe 预算改成 $k \in \{0,1,2,4\}$，
  测端到端 SLO 满足率、成本、失败传播。
- **真机工作流**（stretch）：3 阶段链（如 numpy 预处理 → resnet 推理 → HTML/JSON 后处理），
  任一步 probe 选中 OOM 配置即整链失败。需要新写 `scripts/m5_workflow.py`（OpenWhisk 顺序 invoke）。
- 目的：把"单函数 probe 失败"升级为"工作流端到端失败"，直接对齐 StepConf/ChunkFunc 的读者。

## 6. 实验

### M0 — 重放与分解（0.5 天，零新运行）

- 从真机/仿真重算 `R_user`、`ΔL/ΔA`（精确）与 `ΔC/ΔS`（近似，见 §7），`q0`，`λ_time`。
- 产出：`results/m0_replay.json`；`figures/fig_k_curve.*`、`figures/fig_harm_decomp.*`。
- 判定：H1/H2 在现有数据上是否已可成立；若只能靠价格，明确记录并进入 M1。

### M1 — 真机 k-sweep（1.5–2 天）

- 函数：原 5 个 + §5.2 扩展集（代表性子集）。
- **k=0/1 复用冻结主实验**（`results/realtime/ow_c_*_sine.json`，seeds 0/1/2），
  只新跑 $k=4$（dense）× 3 sessions × 8 窗；配对同一到达序列。
- 新脚本 `scripts/m1_k_sweep.py`：import `deploy/invoke/FUNCS/Policies/reward_of`，
  每窗记录 `p95`、失败原因（OOM/timeout）、probe 后 3 个用户请求的 p50/p95、probe 墙钟、
  deploy API 延迟；输出只写本目录。
- 产出：`results/m1_k_sweep.jsonl`；每函数 k 曲线 + 尾部图。
- 判定：H1/H2/H3。

### M2 — 失败解剖（0.5 天，可并入 M1）

- 对 resnet/matmul 构造"低内存 probe"：确认 OOM 失败确实落在**用户请求**上（A 项），
  而不是只落在 probe 自己身上。
- 记录 failure rate、失败窗口的用户请求数、恢复时间。
- 产出：`results/m2_failures.json`；失败传播表。
- 判定：H2 的机制证据。

### M3 — 价格测量（0.5 天）

- 用 SDK/HTTP 替代 `wsk` CLI 重测 probe 墙钟（现有 8.2 s 含 CLI 开销，是上界）。
- 测 deploy API p50/p95；算 `λ_time`、`λ_$`。
- 把 $\lambda$ 代入 Eq. (1) 的 break-even（`07_simulation.tex:49-53`），标出每个函数/策略的存活区。
- 产出：`results/m3_price.json`；`figures/fig_lambda_vs_breakeven.*`。
- 判定：H5；以及 H2 中"价格是否必要"。

### M4 — 平台臂（可选，2–3 天）

- OpenFaaS（faasd 或 k3d）+ AWS Lambda；只测 probe 代价与失败，不跑策略。
- 函数 3 个（matmul / encrypt / Pillow-resize；不用 resnet，打包太重）。
- 每 (平台, 函数, 内存档) ≥30 次配置变更；Lambda 用 REPORT 的 `Init Duration` 验证冷启动；
  关 Provisioned Concurrency / 不开 VPC；OpenFaaS 必须 scale-to-zero。
- 产出：`results/m4_platforms.json`；跨平台 $\lambda$ 与失败率表。
- 判定：H5 的平台维度；$k^*$ 是否随平台漂移。

### M5 — 工作流（仿真仅预研究；真机链才算证据）

- 仿真：5 条工作流 × $k \in \{0,1,2,4\}$ × 3 seeds；端到端 SLO、成本、失败传播。
- 真机（可选）：3 阶段链 × $k \in \{0,1,2\}$ × 3 sessions。
- 产出：`results/m5_workflow.json`；`figures/fig_workflow_probe.*`。
- 判定：H6。

### M6 — 预测（0.5 天）

- 把每个函数的 `k*`、`ΔA`、`ΔR` 对 prior 的 $t_1$ / RSS 误差画散点；
- 只报方向一致性与排序，不做回归、不拟合阈值（5–9 个点）。
- 产出：`figures/fig_decision_map_measured.*`，替换论文里"illustrative"的 Fig. 8 说法。
- 判定：H4。

## 7. M0 的分解口径与已知近似

- `ΔA = 0.30 × Δsuccess`：**精确**。
- `ΔL = 0.35 × Δ(1 - min(mean_lat / lat_ref, 1))`：**精确**（给定 `lat_ref`）。
- `ΔC`：需要每次请求的 `cost_usd(cfg, lat)`；真机 row 只有 `mem/timeout/mean_lat`，用 `ServiceModel.cost_usd` 近似。
- `ΔS`：`reward_of` 用 p95，真机 row 只有均值；M0 用均值代理并标注，M1 起记录真实 p95。
- 报告方式：`ΔR = ΔA + ΔL + residual`，residual 明确标注为 `C + S + p95 近似误差`。
- 禁止：把 `q0` 的单调上升说成"稠密有害"；必须区分 `quality` 与 `reward`。

## 8. 统计口径

- 配对单位：(function, session, window)；2000 次 bootstrap；session-cluster 作为保守区间。
- 每函数单独报，不先池化；跨函数只做符号计数（5–9 个样本不做回归）。
- k-sweep 用 3 sessions 起步；若 CI 太宽，encrypt/resnet 加到 5 sessions。
- 所有"预测"结论只报方向一致性，不报拟合阈值。

## 9. 验收与分支（写论文前先定）

| 结果 | 论文后果 |
|---|---|
| H1+H2 成立 | "naive 低预算 probe 不安全"，进正文 §VIII/§X |
| H1b+H3 成立 | 稠密不是"坏"，而是"贵"；最优 k 随价格 4→1→0，是本文的核心决策图 |
| H3 不成立（k\* 不随 λ 变） | 退回"单一阈值"，与论文 §10.2 冲突，需解释 |
| H6 成立 | 工作流层面加一节/一段，直接回应 StepConf/ChunkFunc |
| H1–H6 全不成立 | 动机失败：转 prior 跨部署漂移，或降级为 negative result |

**附录资格**：只有真机 OpenWhisk（M1/M2/M5-real）的数字可以进附录；
仿真数字只能出现在"pilot/设计依据"脚注里，不能单独支撑结论。

## 10. 目录与产物

```
motivation_analysis/
  PLAN.md
  README.md
  notes/
    definitions.md
    prior_work_positioning.md
    decisions.md
  scripts/
    m0_replay.py
    m1_k_sweep.py
    m2_failure_anatomy.py
    m3_price.py
    m4_platforms.py
    m5_workflow.py
    m6_predict.py
    analyze.py
  results/
    m0_replay.json  m1_k_sweep.jsonl  m2_failures.json
    m3_price.json   m4_platforms.json m5_workflow.json
    profiles_extra.json
  figures/
    fig_k_curve.pdf
    fig_harm_decomp.pdf
    fig_lambda_vs_breakeven.pdf
    fig_workflow_probe.pdf
    fig_decision_map_measured.pdf
  paper_drafts/
    appendix_motivation.tex
```

## 11. 时间线

- D1–D2：目录骨架 + M0 + H1/H2 现状判定
- D3–D5：M1 + M2
- D6：M3
- D7：M5（仿真）
- D8–D10：M4（可选）+ M5（真机链，可选）
- D11：M6 + `analyze.py` + 附录草稿
- D12：更新 `08_probing.tex` / `10_discussion.tex` 的表述边界（只在结果成立时）

## 12. 风险

- 3 sessions 的 CI 很宽 → k\* 判定不稳；预备 5 sessions。
- OpenWhisk standalone 单机不代表托管平台 → M4 只作外部效度补充。
- probe 墙钟含 CLI/子进程 → M3 必须换 SDK 重测，否则 $\lambda$ 被高估。
- resnet OOM 运行会污染后续窗口 → 每 k 重置 action、串行、失败即记原因。
- 论文 14 页已满 → M0–M5 默认进附录；只有 H1+H2（或 H6）同时成立才提正文。
- 扩展函数需要重新标定（opsweep），成本可能超预期 → 先做 §5.2 的 4 个象限候选，失败则只用原 5 个。
