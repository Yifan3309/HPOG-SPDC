# Serverless 论文工作方向（单一真相源）

> 状态：**Active**。自 2026-10-15 起，`~/serverless_exp` 是本项目论文、方法、仿真与实验代码的**主工作文件夹**。
> 本文档记录方向决策；实验协议、代码实现与结果必须与这里保持一致。

## 1. 一句话定位

在真实 OpenWhisk 标定驱动的 FaaS 仿真中，研究 **operating point 变化**下，
联合建模 **静态 hot-path structure** 与 **动态 data-flow profile** 的 DRL 方法，
是否能改善单函数细粒度 **resource provisioning**。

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

### Method

- 主方法：PPO / DRL
- 可选扩展：Graph RL；只有在结构确实带来独立增益时才使用
- 明确区分 baseline 与 ablation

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
- Online Bayesian Optimization
- HPOG one-line operator rule
- Oracle（小动作空间穷举）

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

- [ ] 确认课程是否严格要求 placement/fusion。
- [ ] 在 `serverless_exp` 建立最小 `sim / env / features / policies / experiments` 分层。
- [ ] 定义 dynamic data-flow trace schema。
- [ ] 完成最小 gate：load-only vs static vs dynamic vs joint。
- [ ] 决定标题是否保留 “Data-Flow / Static–Dynamic”。
- [ ] gate 通过后，再扩到全量与真机验证。

## 12. 相关入口

- 数据与测量协议：`README.md`
- 静态特征：`code/hpog/`、`code/features.py`
- 真机标定：`code/realtime/`
- 仿真环境 / 冒烟 / PPO 预备检查：`code/faasenv/`、`make smoke`、`make preflight`
- 未来真机验证栈（microk8s+OpenFaaS cpuset 口径）：见 `dataset/calib/RECALIB_PLAN.md` “未来扩展”
- 旧论文工作区（历史稿，不是主工作区）：`~/serverless_paper_workspace/`
- CALO 参考实现（只参考，不再打补丁）：`~/serverless/corpora/calo/`
