# Serverless 论文工作方向（单一真相源）

> 状态：**Active**。自 2026-10-15 起，`~/serverless_exp` 是本项目论文、方法、仿真与实验代码的**主工作文件夹**。
> 本文档记录方向决策；实验协议、代码实现与结果必须与这里保持一致。

## 1. 一句话定位

在真实 OpenWhisk 标定驱动的 FaaS 仿真 + 真机中，研究 **operating point 变化**下，
以 **HPOG（Hot-Path Operation Graph）静态表征**为第一层贡献的
**SPDC（Static-Prior + Dynamic-Correction）** 方法，是否能在**训练-free**前提下
改善单函数细粒度 **resource provisioning**；DRL（PPO）作为端到端对照，而非方法本体。

## 2. 已冻结的方向决策

1. **不做 placement / fusion / composition / migration。** 时间不足，且现有 CALO 环境不支持。
2. **任务范围收缩为 Single-function resource provisioning。**
   动作空间是 core / memory / timeout，而不是节点放置或工作流融合。
   **动作空间定稿（2026-10-15）**：`core{1,2,4} × mem{128,256,512,1024}MB × timeout{60,120,300,900}s = 48 档`，
   与 CALO 的 full_48 同规模同结构（他们 48 = mem×arch×timeout），reward 与
   switch_penalty=0.05 / adaptation_penalty=0.05 全对齐。
   依据：核数轴是我们唯一有 cpuset 实测曲线的轴（公开层 53 函数逐工作点 t1/t4/rss）；
   mem 轴语义 = CPU 份额映射 + OOM 风险（rss(n) vs mem）；timeout 轴与 n 经 alpha
   缩放交互产生歧义性，且无需补测（仅成功判定 + 计费截断）。
   arch 轴（x64/arm64）不做（无标定数据）；concurrency 不做动作轴（由 core 派生）。
9. **标定服从设计，不反过来。** 仿真器只依赖 `dataset/calib/profiles.json`
   （标定契约，schema 见 `docs/ENV_SPEC.md`）；现有测量只作 v1 填充。
   mem 轴 / 公开层 init / 更细 n 档的缺口走**补测**（按 PROTOCOL.md 口径重跑），
   禁止为迁就旧标定的缺口修改动作空间、状态设计或 gate 矩阵。
3. **CALO 降级为参考实现与低层 backend。**
   不再继续 patch CALO 原文件；CALO 的标定、service surrogate、PPO 与 baseline 只作为借鉴来源。
4. **在 `serverless_exp` 内完成最小重构。**
   保留可复用低层，重写我们的 env adapter、feature plane、runner 与结果管理。
5. **状态必须包含 operating point `n`。**
   已有 M4 实验显示工作点感知是当前最有力的正面结果。
6. **动态 data flow 必须具备决策时可见性。**
   只能用请求元数据、历史 trace 或可预测 profile；
   不能用同一次执行后的 trace 去指导同一次资源决策。
7. **先做 gate，再决定标题。**
   只有当 static + dynamic + n 稳定优于 static-only / dynamic-only 时，
   才把 “Data-Flow Aware” 或 “Static–Dynamic” 放进主标题。
8. **不把 `code semantic` / `hot-path structure` 当作默认 hero。**
   只有消融实验证明 HPOG 或 joint feature 有独立增益，才把它升级为主贡献。

### 工作区约定（2026-10-18）

- **论文撰写内容**（正文、图表草稿、表格、投稿材料、rebuttal）统一放在 `paper_workspace/`。
- 该目录已加入 `.gitignore`（`paper_workspace/`），**不进入 git**；实验代码与结果仍留在
  `code/`、`results/` 并正常提交。
- 当前大纲：`paper_workspace/PAPER_OUTLINE.md`（本地，不提交）。
- **术语（2026-10-19）**：论文中的 `genie-fixed` 指**离线模型驱动固定配置参考**
  （每个 function / log-n 桶用解析模型选一个固定 mem/timeout），**不是 per-window oracle**，
  也不保证是严格上界。历史记录中未特别说明的 “oracle” 均指该参考；真正的逐窗穷举 oracle 尚未实现。
- **图表决策（2026-10-19）**：主 Fig. 5 采用 Table 6a 的 policy-level cost–latency
  （`fig5_policy_pareto`）；per-function Pareto 为 Appendix A1
  （`figA1_pareto_per_function`），旧 latency/availability 为 Appendix A2
  （`figA2_latency`）。N2–N6 仍为候选；正文保持 9 图。
- 旧 `~/serverless_paper_workspace/` 仅作历史参考，不再作为主写作区。

## 3. 研究问题

> 在 serverless 函数的资源标签随 operating point 与执行路径变化时，
> 仅看负载、静态代码结构或动态 trace 的单一表示是否足够？
> 联合静态 hot-path 与动态 data-flow 的 DRL 策略能否更接近 oracle？

## 4. 方法草案

### Static hot-path structure

- operator class / library call
- loop、branch、call structure
- hot path / critical path 近似
- 可解释的静态性能原型

### Dynamic data-flow profile

- 实际分支与循环次数
- 中间 tensor / array shape
- 临时内存分配与峰值
- 实际 op 序列与数据流路径
- 仅使用决策时可见或可预测的部分

### State

```text
state = [static_hotpath, dynamic_dataflow, operating_point_n, load, history]
```

### Method（定稿：HPOG-SPDC，三层贡献）

- **C1 表征 HPOG**：源码 → AST → 热路径操作图 → 31 维
  （scalar 3 + ops 16 + scale 5 + inter 7；删 `libs`）。零探测、决策时可见、无答案泄漏。
  证据：`ablation_hpog_steps.json`（LR 0.857 vs 仅 AST 形状 0.438，Δ 显著）；
  `prior_order 0.535 > n_order 0.511`（HPOG 改善候选排序）。
- **C2 静态先验**：RF on `HPOG + log n` → `log t1 / multi / rss` + 逐树方差；
  LOO：179 函数 `core_acc .832 / mem_acc .816`；14 函数 `MAE_log t1 1.70`（弱，如实报告）。
- **C3 动态修正**：`ρ_env / ρ_cfg` 在线残差 + CUSUM 触发 + 预算内探测；
  `SPDC-History`（0 探测）与 `SPDC-Probe`（触发探测）两个变体。
- **边界**：PPO 消融 `static_only ≈ n_only`、`static_n` 更差 →
  HPOG 作为**显式先验**有效，塞进高维 RL state 训练不稳；论文主张限定为"表征 + 先验 + 修正"。
- **DRL / BO / rule 均为对照**，不作为方法本体。

## 5. 实验 gate（失败则收缩标题）

最小对比矩阵：

| 变体 | 作用 |
|---|---|
| load-only | 不看代码/数据流是否足够 |
| static-only | hot-path 是否独立有效 |
| dynamic-only | runtime trace 是否独立有效 |
| static + dynamic | 联合表示是否优于单表示 |
| static + dynamic + n | operating point 是否必要 |
| oracle | 动作空间小，可直接穷举 |

必须先证明：`joint > best single`，否则不把 data flow 写进标题。

## 6. 基线计划

保留并重实现：

- Provider Default
- Random
- Greedy
- Online Bayesian Optimization（已实现：`code/policies/bo_policy.py`，GP-EI，输入仅 (n,lam)，
  每步探测预算 B，探测成本计入 reward；`env.probe()`）
- HPOG one-line operator rule
- Oracle（若实现：逐窗穷举；当前实验用 `genie-fixed` 模型参考代替，不是真 oracle）

必须补的消融：

- Static-only PPO
- Dynamic-only PPO
- Joint PPO
- Flat / no-structure PPO

## 7. 论文关键词

主关键词：

- Serverless Computing
- Function-as-a-Service (FaaS)
- Resource Provisioning
- Deep Reinforcement Learning
- Operating Point
- Hot-Path Structure
- Dynamic Data Flow
- Performance Profiling

扩展关键词：

- Calibrated Simulation
- OpenWhisk
- Cold Start
- Resource Scheduling
- Static–Dynamic Fusion
- PPO

## 8. 预选标题

| 类型 | 标题 | 使用条件 |
|---|---|---|
| 推荐主标题 | **Static–Dynamic Aware Deep Reinforcement Learning for Fine-Grained Serverless Resource Provisioning** | 最稳，不夸大数据流 |
| 目标感更强 | **Hot-Path and Data-Flow Aware Deep Reinforcement Learning for Serverless Resource Provisioning** | joint gate 通过后使用 |
| 强调 operating point | **Operating-Point-Aware Deep Reinforcement Learning with Static–Dynamic Profiling for Serverless Resource Provisioning** | n 是最强贡献时使用 |
| 课程推荐风格 | **Fine-Grained Resource Provisioning for Serverless Functions via Static Hot-Path and Dynamic Data-Flow Aware DRL** | 与课程推荐 #10 最接近 |
| 保守兜底 | **Operating-Point-Aware Deep Reinforcement Learning for Fine-Grained Serverless Resource Provisioning** | dynamic data flow 无独立增益时使用 |

## 9. 课程要求风险

课程第一条要求 placement / fusion / composition / migration。
当前方案是 resource provisioning，可能只符合推荐标题 #10 的精神，不符合第一条硬要求。

处理策略：

1. 先确认课程是硬性主题要求，还是接受推荐列表 #10；
2. 若硬卡 placement，则只能：
   - 加一个最小 simulated placement 维度，或
   - 接受主题扣分；
3. 不通过改标题伪装成 placement。

## 10. 代码重构边界

保留 / 借鉴：

- OpenWhisk 真机标定
- warm / cold / burst profile 数据格式
- LightGBM service surrogate
- PPO 与 baseline 参考实现
- workload pattern：sine / spike / decay / random

重写：

- env 接口：`reset / step / state / action`
- static hot-path encoder
- dynamic data-flow encoder
- feature fusion
- experiment runner
- checkpoint / resume
- protocol fingerprint 与结果 manifest

明确不做：

- 继续 patch CALO 原文件
- 用环境变量开关定义方法语义
- 用输出目录名区分实验语义
- 把 tag/head 当作论文核心

## 11. 下一里程碑

- [x] 重构 gate 为 Try-1（48 维 state、HPOG static、reward v1.1、多基线）。
- [x] **M1 噪声模型**（按真机标定）：`code/faasenv/noise.py`（`D_env` 分段突变 / `d_cfg` / `ε_req`），
      `env.py` 注入 + snapshot/restore 覆盖噪声态；`--noise {none,median,worst}`（默认 median）；
      `docs/ENV_SPEC.md §3.1`；`make smoke` 12/12。验证：同 seed 可复现、mode 单调、probe 复原精确。
- [x] **M2 学习式静态先验**：`code/faasenv/static_prior.py`（RF，HPOG+n→log t1/multi/rss，逐树方差）；
      LOO（class 179 函数：core_acc .832 / mem_acc .816；time 14 函数：MAE_log t1 1.70≈弱）；
      `policies/prior_policy.py` + gate 基线 `prior_only`（零探测）。诊断：`results/eval/{static_prior.json, gate_try1.json::prior}`。
      **结论：仅静态先验弱**（gate reward 0.214 < provider_default 0.286 < random 0.523；mem 低估致 OOM）→ 支撑"须在线探测"。
- [x] **M3 rule_probe + 预算曲线**：`policies/rule_probe.py`（先验候选→优先向上探 mem→`env.probe` 取优）；
      `run_gate --rule-budget/--probe-curve/--curve-budgets`。
      完整 5 函数 × 4 pattern × 3 seed（noise=median）：见下方 M4 后的修正表（BO 已修正为跨步有状态）。
- [x] **M4 rl_probe（ours）**：`code/faasenv/probe_adapter.py`（动作=探测预算 k，配置=先验候选前 k 个实测取优；
      观测=48维状态+先验画像/方差6维）+ `code/experiments/run_rl_probe.py`（`make rl-probe`）。
      结果：`k8 R=0.523±0.013 (327 probes)`；`k4 R=0.514±0.003 (190 probes)`。
      **未超过** rule_probe b=4（0.535/256）与零探测 PPO `n_only`（0.579）。
- [x] **修正 BO 基线 bug**：此前每步重建 `BOPolicy`（固定动作，非在线 BO）；改为按 episode 复用。
      修正后（5 函数，noise=median）：`bo b1/2/4/8 = 0.375/0.462/0.520/0.511`（probes 64/128/256/512）；
      **rule_probe b=4 0.535 @256 > BO 0.520 @256**。
- [ ] **M5** 真机混合验证（先验+探测，`ow_policy_eval.py` 扩展）。
      - [x] 仿真 SPDC（静态先验 + 动态修正）：`policies/correct_probe.py`、`run_correct_ablation.py`。
        R0（5 函数×4 pattern×3 seed）：`correct_probe 0.576`（94 探测）≈ `history_correct 0.573`（0 探测）
        ≈ PPO `n_only 0.579`；且 **> rule_probe 0.535 / BO 0.511**（探测少得多）。
        **候选序消融：prior_order 0.535 > n_order 0.511 > random_order 0.465** → 静态先验净贡献 +0.070。
        预注册 regime：R1 短 episode、R2 worst 漂移、R3 d_cfg↑；`correct_probe` 在 R2/R3 略高于 history（+0.005/+0.000）。
        结论：**"静态做先验、动态做修正"成立**；免费历史已很强，付费探测边际小但方向为正。
      - [ ] 真机：`prior_only / history_correct / correct_probe / probe_random_order` 已接入 `ow_policy_eval.py`（真机探测=deploy+invoke，记账 probe_invocations/deploy_count/probe_wall_s）。
      - [x] 真机冒烟（fb_matmul/sine，4 窗口，budget=1）：`provider_default(256,60)` succ .82–.95、lat 20–41s；
        `prior_only(512,60)` succ 1.0、lat ~13s；**`history_correct(1024,300/900)` succ 1.0、lat ~5s**；
        `correct_probe` 与 history 相同（succ 1.0 未触发探测，符合"无需探测则不探"）。
        产物：`results/realtime/ow_c_fb_matmul_sine.json`。**结论：真机上"先验+修正"把延迟 13s→5s；奖励因 latency 项在 3s 饱和而不敏感（需改奖励口径或加漂移/失败触发）。**
      - [x] 真机奖励口径修正：`reward_of(..., lat_ref)` 用**函数相对 SLO**（`lat_ref=max(3000, 2.5·t_service(512MB,n_hi))`），
        避免重函数延迟饱和；新增 `--overload-window/factor`（人为漂移/超载触发探测）与 `--force-probe-every`。
        真机矩阵 A：`fb_matmul/sine`，5 窗口×2 会话，overload@w2 ×2.5，policies `prior_only/history_correct/correct_probe/probe_random_order`。
        结果（2 会话均值）：`prior_only 0.300 / succ 1.0 / lat 13.2s`；`history_correct 0.440 / 1.0 / 5.1s`；
        `correct_probe 0.424 / 1.0 / 5.1s`（未触发探测）；`probe_random_order 0.316 / succ 0.52`（随机探测选 128MB→失败）。
        强制同预算探测（4 窗口）：`history 0.336 / correct_probe 0.334 / random_order 0.283`；
        prior-guided 探测把 timeout 调到 60/120，但**未超过 history**（探测+冷启动开销抵消）。
        产物：`results/realtime/ow_c_fb_matmul_sine_overload.json`、`..._forceprobe.json`。
        **真机结论：先验+历史修正显著有效（13s→5s）；探测排序很重要（prior ≫ random）；但在本场景付费探测未有净增益。**
        要证"探测必要"，需构造**历史不足**场景（切换配置/冷启动新配置/故障注入），而非单纯超载。
      - [x] **P0 配额下降（仿真 R4）**：第 32 步起 mem≤512（`max_consec_fail=3` 允许恢复）。
        结果：`prior_order 0.508 > history_correct 0.503 > n_order 0.500 > correct_probe 0.476
        > random_order 0.474 > greedy 0.458 > provider 0.408 > prior_only 0.282`。
        **发现：突发配额变化下，"主动、先验排序的探测"优于" реактивная 触发探测"**（后者先吃 1–2 窗失败）；
        但相对 history 的净增益仍小（+0.006）。产物：`results/eval/correct_ablation_R4b.json`。
      - [ ] 真机配额下降（P0-real）进行中：`--quota-drop-window 3 --quota-drop-max-mem 512`。
      - [x] **P0 真机配额下降**（fb_matmul/sine，6 窗口，drop@w3 到 512MB）：
        `history_correct` pre 0.321 / post 0.300（512/60，16.6s，succ 1.0）；
        `correct_probe` pre 0.345 / post 0.300（512/60，12.6s，**0 探测**——触发未发生）；
        `prior_order` pre 0.389 / post 0.300（6 探测，仍 512/60）；
        `random_order` post 0.291 / succ 0.46（随机探到 128/256 → 失败）。
        产物：`results/realtime/ow_c_fb_matmul_sine_quotadrop.json`。
        **G1 判定：在"约束可观测"的配额场景下，探测没有净增益；先验+修正已给出 512/60。
        探测的价值只可能在"约束/行为不可观测、需试探发现"的场景。**
- [x] **真机扩规模：5 函数可行性**（2026-10-17）：
      富运行时镜像 `sc-ow-python-np:nightly`（numpy/opencv/boto3/jinja2/pyaes/onnxruntime/pillow/psutil/py-cpuinfo）；
      ResNet 模型、ImageNet 标签、face 样例视频烘入 `/opt/ow_assets`。
      5 函数全部可部署可调用：`fb_matmul`、`sebs_110_dynamic_html`（返回 html_len）、
      `xfb_text_encrypt`（sample bucket，真机 n∈[64,512]）、`xfb_multimedia_resnet`（512MB+）、
      `fb_face_detection`（boto3→本地 shim）。
      新增 `code/realtime/ow_actions.py`（打包）与 `ow_policy_eval.py --functions`（多函数）；
      可行性冒烟全部通过。
      扩规模矩阵（启动于 2026-10-17）：5 函数 × 8 窗 × 3 会话 × 8 策略
      （provider_default / greedy / genie_fixed / prior_only / history_correct /
      correct_probe / bo_online / probe_random_order）。
      产物：`results/realtime/ow_c_<fn>_sine.json`；日志 `results/realtime/scale_run.log`；
      汇总脚本 `code/realtime/ow_scale_summary.py`。
- [x] **主体结果冻结**（2026-10-18）：commit `ce9fe73`，tag `paper-main-2026-10-18`。
      真机 5 函数 × 8 策略 × 8 窗 × 3 会话（960 policy-windows）；
      SPDC-History 均值 0.756 ≈ `genie-fixed` 0.761（Δ +0.0056，CI 含 0），比 provider +18.9%、prior +25.0%。
- [x] **拓展（workshop, 纯仿真 Pilot）：残差 PPO**（2026-10-18）：
      基座 SPDC-History；4 个残差动作 `{accept, probe_up, probe_down, probe_prior}`；
      训练时对 prior 注入偏差（LogNormal σ=0.4，20% 强偏差 ×0.5/×2，25% R4）。
      结果（5 函数 × 4 pattern × 3 eval seed，50k steps × 2 train seeds）：
      - `std`: residual 0.583 > history 0.573（配对 +0.010，CI [0.003, 0.019]）
      - `bias`（held-out 先验低估 t1×0.5, rss×0.5）: 0.550 > history 0.475
        （**+0.075**，CI [0.035, 0.123]），也 > correct_probe 0.537
      - `R4`（quota drop）: 0.530 > history 0.503（+0.028，CI [0.012, 0.045]）
      - 探测率：std ≈0.11/窗、bias ≈0.44/窗、R4 ≈0.05/窗 → **学会按需探测**
      判定：**PASS**。产物 `results/ext/rl_residual_pilot.json`；
      代码 `code/faasenv/residual_adapter.py`、`code/experiments/run_rl_residual.py`。
      说明：以上为**纯仿真** Pilot；真机迁移结果见下条。
- [x] **拓展（workshop, 真机）：残差 PPO 迁移（best-checkpoint）**（2026-10-19）：
      模型用 500k-budget best checkpoint（seed1，sim validation 选中 @307.2k），
      per-function prior、`rss_decay=off`；真机 5 函数 × 8 窗 × 2 会话 × 3 策略
      （history / probe_random / residual）= 240 policy-windows。
      结果（配对 vs history，window CI；session-cluster 见 JSON）：
      - `xfb_text_encrypt`: **+0.0710 [+0.0328,+0.1138]**（session CI 跨 0）；
        random probing +0.1108，residual 更保守
      - `fb_matmul`: +0.0065 [−0.0122,+0.0258]
      - `sebs_110_dynamic_html`: **+0.0087 [−0.0002,+0.0182]**（session [+0.0056,+0.0118]）
      - `xfb_multimedia_resnet`: +0.0102 [−0.0054,+0.0251]；random probing −0.3901
      - `fb_face_detection`: −0.0019 [−0.0041,0.0000]（session CI 含 0）
      - 5 函数均值：**+0.0189 [+0.0026,+0.0456]**；probe_random −0.0811（CI 含 0）。
      行为：probe rate matmul/face/resnet = 0，sebs/encrypt = 0.25；
      deploys/ep = 3/2/5.5/2.5/1（history 3/2/3/1/1）。
      **只有 encrypt 单函数显著；residual 在 encrypt 上仍弱于 random probing。**
      口径：canonical `results/ext/rl_residual_real_summary.json` = best all5；
      旧 50k final 归档 `results/ext/archive/rl_residual_real_summary_50k_final.json`，**不写入论文**。
      产物：`results/ext/realtime/ow_residual_best500k_s1_<fn>_sine.json`、
      `results/ext/rl_residual_best500k_s1_all5.json`、模型
      `results/ext/models/sweep_500000_s1/ppo_residual_s1_best.zip`；
      代码：`code/experiments/train_rl_residual_models.py`、`code/realtime/run_real_residual.py`、
      `code/realtime/ow_residual_real_summary.py`（`RealResidualPolicy` 在 `ow_policy_eval.py`）。
      边界：手写 probe/switch 适配（latency baseline 0.85、`lat_ref` 上界、rho≥2 判失败、probe cache）；
      reward 不含 probe penalty；仅 sine、2 会话、单机；未跑 R4 真机残差。
- [x] **拓展（workshop, 训练预算 / checkpoint 选择）**（2026-10-19）：
      50k/150k/300k/500k × 3 seeds；每 25k 在 sim `std/bias/R4` 评估，按 `std/bias`
      验证 reward 选 best checkpoint。best score = +0.0039/+0.0045/+0.0054/+0.0056；
      best bias Δ ≤ +0.0026；best checkpoint 常出现在 25k–307k，final 有时更差。
      训练更久不再明显改善，因此真机使用 sim best checkpoint，而不是 final；
      该对照作为 Fig. S1 / Table S1，不把它写成 residual 失败结论。
      产物：`results/ext/models/sweep_summary.csv`、`sweep_summary.json`、
      `sweep_*_s*/metadata.json`；脚本 `code/experiments/train_rl_residual_models.py`
      （`--eval-every`）、`code/experiments/summarize_rl_residual_sweep.py`。
- [x] **主体真机结果：修正统计**（2026-10-18）：
      `code/realtime/ow_paired_analysis.py` → `results/paper/real_main_paired.json`。
      按 (function, session, window) 配对 bootstrap（2000 次），并给 session-cluster 敏感性 CI。
      修正 probe/deploy 计数：row 内是**累计值**，按 episode 取末值
      （旧 `ow_scale_summary.json` 的 probes/deploys 是累计行求和，偏大；以新产物为准）。
      关键结果：history ≈ genie（−0.0004，CI [−0.0028, 0.0017]）；
      encrypt 上 probe_random **+0.107**（session CI [0.100, 0.111]）、provider +0.057；
      resnet 上 provider −0.601、BO −0.510；matmul 上 history 最佳；
      correct_probe 仍为 **0 探测**（trigger inert）。
- [ ] 确认课程是否严格要求 placement/fusion。
- [ ] 决定标题是否保留 “Data-Flow / Static–Dynamic”。

## 12. 相关入口

- 数据与测量协议：`README.md`
- 静态特征：`code/hpog/`、`code/features.py`
- 真机标定：`code/realtime/`
- 真机决策验证（目标 C，mem×timeout 空间）：`code/realtime/ow_policy_eval.py`、`make real-c`
- 仿真环境 / 冒烟 / PPO 预备检查：`code/faasenv/`、`make smoke`、`make preflight`
- 静态先验（学习式画像）：`code/faasenv/static_prior.py`、`make prior`
- 未来真机验证栈（microk8s+OpenFaaS cpuset 口径）：见 `dataset/calib/RECALIB_PLAN.md` “未来扩展”
- 论文撰写工作区（本地、gitignored）：`paper_workspace/`；大纲 `paper_workspace/PAPER_OUTLINE.md`
- 旧论文工作区（历史稿，仅参考）：`~/serverless_paper_workspace/`
- CALO 参考实现（只参考，不再打补丁）：`~/serverless/corpora/calo/`
