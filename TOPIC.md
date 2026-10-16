# 论文题目与主题（提炼版）

> 本文档是题目与主题的**提炼快照**；决策细节以 [`RESEARCH_DIRECTION.md`](RESEARCH_DIRECTION.md) 为单一真相源。
> 更新本文件时必须同步核对那份文档，两者冲突以 RESEARCH_DIRECTION.md 为准。

## 1. 题目（推荐主标题）

**Static–Dynamic Aware Deep Reinforcement Learning for Fine-Grained Serverless Resource Provisioning**

- 中文：面向细粒度 Serverless 资源供给的静态-动态感知深度强化学习
- 状态：**默认标题**。gate 通过后可升级为下面 §5 的强化版。

## 2. 一句话主题

> 当 serverless 函数的资源需求同时由**代码结构**（静态）、**执行路径与数据流**（动态）
> 和**工作点**（输入规模 n）决定时，单一表示不足以支撑资源供给决策；
> 本文用联合建模静态 hot-path 结构、动态 data-flow profile 与 operating point 的
> DRL 策略，在标定仿真中逼近 oracle 级 provisioning。

## 3. 研究问题（论文 Introduction 的锚点）

> 资源标签是 **(函数, 工作点)** 的属性，不是函数的固有属性 —— 固定单一工作点的
> 标签会系统性偏乐观。在此前提下：
> ① 仅靠负载 / 静态代码 / 动态 trace 的单一表示是否足够？
> ② 联合静态 + 动态 + 工作点的 DRL 策略能否更接近 oracle？

## 4. 三条贡献线

| 线 | 内容 | 来源 |
|---|---|---|
| 表示（主论文） | 静态 hot-path ⊕ 动态 data-flow ⊕ n 的联合 DRL 供给，gate 矩阵裁决 | 本仓库 `code/sim` + `code/policies` |
| 数据集与协议（C2） | cpuset 单一口径、显式工作点、139 函数、test-retest 翻转率 | 本仓库 README / `dataset/` |
| 表示负结果（C4） | 分类层学习式表示无增益 → 与决策层结果对照，强化"口径与决策层才有效"论点 | `~/serverless_paper_workspace` |

## 5. 标题升级条件（gate 判决）

| gate 结果 | 标题 |
|---|---|
| joint > best single（默认） | **Static–Dynamic Aware DRL for Fine-Grained Serverless Resource Provisioning** |
| joint + dynamic 独立增益显著 | **Hot-Path and Data-Flow Aware DRL for Serverless Resource Provisioning** |
| 仅 n 有效，dynamic 无增益 | **Operating-Point-Aware DRL for Fine-Grained Serverless Resource Provisioning**（兜底） |

## 6. 关键词

Serverless Computing · FaaS · Resource Provisioning · Deep Reinforcement Learning ·
Operating Point · Hot-Path Structure · Dynamic Data Flow · Performance Profiling ·
Calibrated Simulation · OpenWhisk

## 7. 不可违背的纪律（写进论文前自查）

1. 动态 trace 只用**决策时可见**部分（元数据 / 历史 / 可预测 profile）。
2. 工作点 `n` 必须进 state；所有标签与结论**声明测量口径**。
3. gate 不通过就不把 Data-Flow / Static–Dynamic 写进标题。
4. HPOG / code semantic 不是默认 hero，须由消融授予。
5. 不做 placement / fusion / composition / migration。

## 8. 与近期工作的差异（novelty 防线）

- vs **Paragon / StepConf / SLAM / Shabari**：他们靠在线探测；我们零探测、看代码结构。
- vs **Input-Based Ensemble (2024)**：他们用输入做监督式 memory 配置；无 RL、无代码结构、无口径纪律。
- vs **CALO**：标定仿真 + PPO 思路同源；我们 state 含 operating point 与代码结构，且以口径纪律为核心。
- vs **faas-sim / CloudSimSC / simfaas**：通用 FaaS 仿真器均无 operating point 策略状态与代码特征通道（我们的仿真借其骨架：simfaas 状态机 + faas-sim requestgen + OpenWhisk surrogate）。

## 9. 相关文档

- 方向与决策记录：`RESEARCH_DIRECTION.md`
- 测量协议与数据集：`README.md`、`docs/PROTOCOL.md`、`docs/SELECTION.md`
- 仿真层设计：`docs/ENV_SPEC.md`（待写，配方已定：simfaas 内核 + surrogate + 决策时可见 trace）
- 历史稿（只读）：`~/serverless_paper_workspace/`
