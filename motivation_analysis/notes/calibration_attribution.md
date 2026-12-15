# 标定归因诊断（Phase 0）

日期：2026-10-31
脚本：`code/eval/attr_calibration.py`
产物：`results/eval/calibration_attribution.json`

## 结论先行

1. **论文主表用的是 legacy 打分路径**（`score_fix=False`），而方法与 §IV-E 描述的是
   `score_fix=True`（函数相对 `lat_ref`、无 M/M/1 排队项）。证据：主表 5 个
   `history_correct` 均值与 `ow_c_*_sine.json`（无 `score_fix` 字段）逐一吻合，
   而与 `ow_c_m3_*`（`score_fix=True`）不一致。
2. **修正打分后，主结论发生变化**：
   - encrypt history 从 0.550 升到 0.726；
   - resnet history 从 0.851 升到 0.953；
   - 随机探测在 encrypt 上从 **+0.107（legacy）翻成 -0.088（score_fix）**；
   - residual 在 encrypt 上从 +0.071 缩到 +0.013，全函数平均约 +0.001。
3. 因此"probing pays on encrypt"目前是 **legacy 打分 artifact**：legacy 在 encrypt 上
   选了 128MB/900s，随机探测找到 512MB；修正打分后 history 自己就选 512MB。
4. 真机控制器确实用了标定真值（`sm.service_ms(fp)`），RF prior 只提供 RSS/std；
   prior-driven 与 calibrated 的决策差异很大（config match 0–62%），且 prior 打分
   系统性高估 reward（如 encrypt pred 0.85 vs calibrated 0.43），与 prior 低估
   延迟一致。
5. history 残差不是装饰：在 calibrated 打分下关掉残差，matmul/face/sebs 的决策
   改变率为 0.875/0.875/0.542；encrypt/resnet 为 0。说明残差主要在中等规模函数上
   修正标定模型误差。

## 数据

| 函数 | legacy hist | m3 hist (score_fix) | m3r Δrandom | m3r Δresidual |
|---|---:|---:|---:|---:|
| matmul | 0.4698 | 0.4733 | -0.0657 | +0.0015 |
| face | 0.9731 | 0.9778 | -0.0150 | -0.0033 |
| sebs | 0.9339 | 0.9545 | -0.0496 | -0.0048 |
| encrypt | 0.5502 | 0.7256 | **-0.0884** | +0.0132 |
| resnet | 0.8506 | 0.9531 | -0.4470 | -0.0017 |

（m3r 为 2 sessions；legacy/m3 为 3 sessions。Δ 为同 (function, session, t) 配对。）

## 归因（legacy 口径，3 sessions）

- `calibrated+res` 精确复现冻结决策（match=1.000，5/5 函数），replay 可信。
- `calibrated-nores` 在 matmul/face/sebs 上大量改变决策 → 残差有真实贡献。
- `prior+res` 与 `calibrated+res` 的 config match 很低（matmul 0.167、sebs 0.000、
  encrypt 0.000、resnet 0.250），说明 prior 与 calibrated 选的档位差异大。
- `prior_only` 与 calibrated 的 config match 全为 0，且 resnet/encrypt/sebs 上
  measured reward 明显更低（resnet 0.25 vs 0.851），与 OOM/内存低估一致。

## 对论文的影响

- 主表、条件探测表、residual 表、abstract、C1–C3、conclusion 都需要在
  `score_fix=True` 口径下重建；否则论文描述的方法与报告的实验不一致。
- 修正后的负面结果更强：**calibration 之后 k=1 探测在所有函数上都不划算**。
  这与标题一致，但需要把"probing pays on encrypt"改成"只有未标定/prior-driven
  时探测才可能付钱"。
- 双模式（prior vs calibrated）可以把故事讲完整：
  - calibrated：标定替代探测，k=1 不划算；
  - prior：encrypt 上 prior 低估，探测可能付钱；
  - trigger 的作用是在没有标定时决定何时 probe。

## 建议的 Phase 3 矩阵（3 sessions，score_fix=True）

- 5 函数 × 3 sessions × 8 窗
- 策略：`provider_default`, `prior_only`, `greedy`, `bo_online`,
  `probe_random_order`, `calibrated_history`, `prior_history`,
  `prior_trigger_T1/T3/T5`, `genie_fixed`
- 先跑 `calibrated_history` + `prior_history` + `probe_random_order` +
  `genie_fixed` 四个，确认 sign；再补 trigger 变体。
- 产物目录：`results/realtime_fix/`

## 未决

- 是否把 legacy 主表整体替换为 score_fix 主表（推荐），还是两套都报？
- prior-driven 在 resnet 上可能 OOM，需要安全门；是否值得为故事跑？

## Pilot（score_fix=True，encrypt，session 0）

| policy | mean R | probes/8 | 说明 |
|---|---:|---:|---|
| calibrated_history | 0.7309 | 0 | 选 512MB |
| prior_history | 0.7264 | 0 | 也选 512MB |
| prior_trigger_T1 | 0.7293 | 6 | 触发正常，但基本无收益 |
| prior_trigger_T3 | 0.7151 | 0 | 与 prior 同决策，差异是 run 间噪声 |
| prior_trigger_T5 | 0.7268 | 0 | 同上 |
| probe_random_order | 0.6302 | 8 | **-0.10，探测有害** |

结论：修正打分后，encrypt 上 random probing 从 legacy 的 +0.107 翻成 -0.10；
prior 与 calibrated 都选 512MB，trigger 即使正常触发也只 +0.003。
"probing pays on encrypt" 是 legacy 打分 artifact（legacy 让 history 选 128MB）。

## Pilot 暂停点（2026-10-31 18:55）

- 已停：`ow_c_pilot_xfb_text_encrypt_sine.json`，88 行，JSON 完整。
- 已完成单元（8 窗/单元）：
  - calibrated_history s0; genie_fixed s0
  - prior_history s0,s1
  - probe_random_order s0,s1
  - prior_trigger_T1 s0,s1
  - prior_trigger_T3 s0,s1
  - prior_trigger_T5 s0
- resnet 未开始；encrypt session 2 未开始。
- 续跑：去掉 `--no-resume`，其余参数保持一致：
  `python code/realtime/ow_policy_eval.py --functions xfb_text_encrypt xfb_multimedia_resnet --policies calibrated_history prior_history probe_random_order prior_trigger_T1 prior_trigger_T3 prior_trigger_T5 genie_fixed --pattern sine --windows 8 --sessions 3 --seed 0 --probe-budget 1 --probe-reps 1 --score-fix --outdir results/realtime_fix --tag pilot`
- 注意：中断时正在执行的 policy-session 没有落盘，会重跑；已完成的不会重复。
