# 决策记录

按时间倒序。每条写：日期 / 决策 / 理由 / 影响。

## 2026-10-22

### D1. 目录放在仓库根

- 决策：`motivation_analysis/`（非 `paper_workspace/` 下）。
- 理由：实验脚本与数据需要纳入 git；`paper_workspace/` 被 gitignore。
- 影响：所有新产物只写本目录。

### D2. 主结论不预设价格

- 决策：价格（$\lambda$）是可选机制；主结论优先看质量伤害（A/S）。
- 理由：只证"probe 贵"会被读成"那就别 probe"，只支持 zero-probe 一半；
  且仿真里 k=8 的下降来自 0.01 罚价，不能当科学证据。
- 影响：H1/H2 优先；H5 加分。

### D3. 稀疏不是卖点

- 决策：不主张"稀疏优于稠密"是新颖性；卖点是 $k^*$ 可由 prior 误差预测
  + probe 失败外部性未被 prior work 计价。
- 理由：COSE（~5 样本）、Parrotfish（cost-aware sampling）、Sizeless（zero-probe）已覆盖稀疏/零探测。
- 影响：Related Work 与 Contribution 的措辞按 `prior_work_positioning.md`。

### D4. 扩展函数与工作流

- 决策：允许从 33 个可运行公开函数中按象限选 4 个扩展；仿真工作流优先，真机链为 stretch。
- 理由：5 个函数、单机的外推性弱；工作流层面能放大 probe 失败。
- 影响：M1 函数集可到 8–9；M5 先跑仿真（`code/sim/run_supply.py:WORKFLOWS`）。

### D5. 先做 M0（零成本）

- 决策：先用现有数据重放与分解，再决定是否跑真机。
- 理由：resnet/matmul 的 A 项伤害已经可见；先确认结论不依赖价格。
- 影响：M0 产出 `results/m0_replay.json` 后才开 M1。

### D7. M0 结论（已执行）

- 决策：主证据改为"naive/dense probing 的 A/L 伤害"，不再用仿真 reward 曲线。
- 理由：真机 4/5 为负、A+L 解释 73.8%、resnet 失败一半；仿真 q0 到 k=8 单调上升。
- 影响：M1 必须记录 p95 与失败原因；M5 用 resnet 做失败级联；价格只作 M3 的可选机制。

### D6. M0 的分解近似

- 决策：`ΔA`、`ΔL` 精确；`ΔC` 用 `ServiceModel.cost_usd` 近似；`ΔS` 用均值代理并标注。
- 理由：真机逐窗记录只有 `mean_lat_ms`，没有 p95 与逐请求成本。
- 影响：M1 起记录真实 p95，消除 S 的近似。

### D8. 证据等级与 AWS 可移植性

- 决策：仿真只作预研究；附录证据必须来自真机 OpenWhisk。
- 决策：新增函数必须 AWS 易部署（单文件、轻依赖、zip <50–250 MB、无 VPC/S3/DB/GPU）。
- 理由：用户明确要求；仿真与真机共享 profiles，不能独立佐证。
- 影响：M5 降级为设计工具；优先在 `py_loop/py_sort/np_dot/np_einsum` 与轻量公开函数中扩函数。

### D9. M1 pilot 信号：dense 可能更安全，不是更有害

- 观察：resnet k=1/2 succ=0.50，k=4 succ=1.00（2 窗口 pilot）。
- 含义：这套 harness 里多 probe 会实测更多候选，反而降低失败；"稠密有害"可能只成立于价格。
- 决策：正式 sweep 同时报 `R_user(k)` 与 `R_net(k)`；等 full2 数据再改 H1/论文措辞。
- 影响：若确认，主叙述改为"naive 低预算 probe 不安全；稠密 probe 贵"。

### D10. 复用冻结 k=0/1，只新跑 k=4

- 决策：主实验的 k=0（history）与 k=1（probe_random_order）直接复用
  `results/realtime/ow_c_*_sine.json`（seeds = 0/1/2，与 `m1_k_sweep.py` 的 seed=session 一致），
  只新跑 k=4（dense）。
- 理由：冻结数据已有 3 sessions × 8 窗，省掉 2/3 的机时，且配对条件相同。
- 影响：`m1_combine.py` 按 (function, session, t) 配对，并断言 n/arrivals 一致。

### D11. M1 正式结果：dense 不差，naive 才差；k* 随价格移动

- 数据：3 函数 × {0,1,4} × 3 sessions × 8 窗 = 72 窗/函数。
- 结果：k=4 在三个函数上都优于 k=1；k=1 在 matmul/resnet 上 A 项伤害（succ 0.71/0.50）。
- resnet：k=0 仍最好（0.851 vs 0.706）；k=4 的失败窗口全在 128 MB（OOM）。
- 价格：上包络 k*(λ)：encrypt 4→1→0（0.019/0.107），matmul 4→0（0.012），resnet 恒 0。
- 决策：论文措辞改为"calibrate first, then choose k based on prior error and probe price"；
  删除"dense is harmful"。
- 影响：H1/H1b/H2/H3 已按此重写；附录用真机 M1 表 + 两张图。

### D12. 现象审计（P1–P4）确认

- 决策：以 `notes/phenomenon_audit.md` 为附录候选；只陈述"机制发生"，不陈述收益。
- 证据：deploys 4.7–4.9/窗；成功的 probe 100% cold；用户 cold share 0%→13–21%；
  resnet/matmul 失败 probe 全部 mem<RSS；k=1 整窗失败 12/6 个。
- 措辞：把 "cold-start jitter" 限定为 cold-start exposure；p95 待补。
- 影响：下一步做受控注入，分离 probe 执行 vs 配置变更。

## 待定

- M1 是 3 sessions 还是 5 sessions（取决于 M0 的 CI 宽度）。
- M4 是否排进本轮（等 M1/M3 结果）。
- 扩展函数最终名单（按 §5.2 的规则跑完再定）。
