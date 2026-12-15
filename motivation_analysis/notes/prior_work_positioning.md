# Prior Work 安全边界

目标：既能说清差异，又不被审稿人抓住"你忽略了已有工作"。

## 1. 最近的三篇（已在论文 `refs.bib`）

| 工作 | 做法 | 与我们重叠 | 我们必须承认 |
|---|---|---|---|
| COSE (INFOCOM'20) | 统计学习 + BO，约 5 个样本，15 个样本内 95% 收敛 | 稀疏采样、配置搜索 | **稀疏已经是 prior art**；他们明确优化样本数 |
| Parrotfish (SoCC'23) | 参数回归 + cost-aware sampling，探索成本降 1.81–9.96× | 探测成本、在线回归 | **他们明确把探测成本纳入目标** |
| Sizeless (Middleware'21) | 单点被动监控预测其它内存档，15.3% 误差，79% 最优 | zero-probe 先验 | 他们也是 zero-probe，且更早 |

来源：`web_search/notes/literature_review.md:35-37`。

## 2. 不能写的句子

- ❌ "prior work ignores the cost of measurement."
  （COSE/Parrotfish 明确优化它。）
- ❌ "we are the first to use sparse probing."
  （COSE 5 样本、Parrotfish cost-aware sampling。）
- ❌ "we are the first zero-probe method."
  （Sizeless 已是 zero-probe。）
- ❌ "cold start is an open problem."
  （红海；且我们不做冷启动测量论文。）

## 3. 可以写的差异（按证据强度排序）

1. **校准替代了前几个 probe**：COSE/Parrotfish 从零开始搜索；我们问的是
   "在已有校准 prior 之后，是否还需要任何 probe"。证据：H3（$k^*$ 塌缩）、
   history ≈ genie-fixed（`06_main_results`）。
2. **probe 失败的外部性**：探测可能选中 OOM 配置，失败由用户流量承担；
   COSE/Parrotfish 的价格模型是样本/时间成本，不含失败请求的 A 项损失。
   证据：resnet `random probe succ=0.500` vs history `1.000`；H2。
3. **决策方向可由 prior 误差预测**：$t_1$ 误差 → 收益；RSS 误差 → 安全性。
   证据：H4 + 论文 Fig. 8 的实测版。
4. **平台间 $k^*$ 漂移**（若 M4 成立）：没有通用阈值，与平台冷启动/失败 profile 有关。
   证据：H5 的平台维度。

## 4. 与 StepConf / ChunkFunc 的关系

- StepConf：工作流级在线 profiling，9.8 probes/workflow（`results/sim/table_T4.json`）。
- ChunkFunc：payload 影响配置。
- 我们的工作流臂（M5）不是重复它们，而是问：**在已经有校准先验的工作流里，
  稠密 probe 是否会把端到端 SLO 弄坏**。安全表述：
  "StepConf/ChunkFunc optimize how to profile a workflow; we ask whether the
  profile budget can be spent at all after calibration, and what a failed probe
  costs the end-to-end path."

## 5. 引用缺口（写作前补）

`paper_workspace/paper/refs.bib` 目前**没有任何**冷启动/benchmark 文献。
M4 若做，需要补：
- ServerlessBench（Yu et al.）
- Serverless in the Wild（Shahrad et al.）
- 至少一篇冷启动测量/综述
先走 `web_search/` 工作流验证，不直接凭记忆写 bib。
