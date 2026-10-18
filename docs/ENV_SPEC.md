# ENV_SPEC — 仿真环境规格（v1，冻结稿）

> 状态：**Active**。本文档是仿真层设计的单一真相源；实现必须与此一致。
> 上位文档：`RESEARCH_DIRECTION.md`（方向决策 §2.2 动作空间、§2.9 标定契约原则）。

## 0. 设计原则

1. **标定服从设计**：env 只依赖标定契约文件 `dataset/calib/profiles.json`；
   数据缺口走补测，禁止为迁就旧标定修改设计。
2. **借开源，不重复造轮子**（已逐行核对源码，借鉴处在代码注明）：
   - 冷启动阻塞语义（cold 期间到达 → `max(arrival, cold_end)` 起处理）← simfaas `ParFunctionInstance.arrival_transition`
   - 窗口批处理形态（到达时刻 + 服务时间 → 延迟批）← CALO `environment.py::simulate_batch`
   - 成本公式 / switch·adaptation penalty / episode 提前终止 ← CALO `environment.py` / `dynamic_environment.py`
   - 负载 pattern 乘子公式（sine 周期 20 / spike 每 15 步 2.5 / decay 2.2−i/18 / random lognormal）← CALO `workload_sources.py::_load_multiplier`
   - 工作点缩放 `t(n)=t(n0)·(n/n0)^alpha` ← CALO `service_model.py`（alpha 实测来源）
   - **我们的扩展**（开源项目均无）：n 档位轨迹驱动工作点、配置切换触发实例重建、
     `peek()` 决策时可见接口（n/到达率作为请求元数据合法可见）
   - faas-sim 只借其 trace-driven 分层思想与 oracle 接口形态，不引其代码（SimPy 依赖过重）
3. **决策时可见性**（方向决策 #6）：dynamic 特征只含元数据/历史/可预测 profile。
4. v1 冒烟**只验跑通，不判胜负**；胜负由 Phase-2 gate 实验（§7）裁决。

## 1. 动作空间（48 档，与 CALO 对齐）

```
action = (core, mem_mb, timeout_s)
core    ∈ {1, 2, 4}
mem_mb  ∈ {128, 256, 512, 1024}
timeout ∈ {60, 120, 300, 900}        # 秒，函数执行时限
```

- 平铺索引 0..47，语义见 `code/faasenv/action_space.py`。
- 不做：arch（无标定）、concurrency（由 core 派生：实例并发槽 = core）。

### 三轴的仿真语义

| 轴 | 语义 | 数据来源 |
|---|---|---|
| core | cpuset 有效核数 → 服务时间除以实测加速曲线 | 公开层逐工作点 t1/t4 实测；t2 对数插值 |
| mem_mb | ① CPU 份额节流：`c_eff = min(core, mem/512)`；② OOM 判定：`rss(n) > mem` → 请求失败 | rss 逐工作点实测（opsweep） |
| timeout | `latency > timeout` → 失败，计费按 timeout 截断；`success_rate ≤ 0` → episode 截断 | 机制参数，无需标定 |

## 2. 标定契约 `dataset/calib/profiles.json`

```json
{
  "version": "v1",
  "functions": [{
    "name": "xfb_multimedia_grayscale",
    "corpus": "xfbench",
    "init_ms": 120.0,                  // 冷启动 init（缺省用 corpus 均值）
    "ops": [{                          // 每函数 ≥2 个工作点，升序
      "op": "small", "n": 64,
      "t1_ms": 300.1, "t2_ms": null, "t4_ms": 295.9,   // null = 插值
      "rss1_mb": 111.8, "rss4_mb": 111.6,
      "alpha_time": 1.0,               // t(n) 增长指数（实测优先，缺省 1.0）
      "alpha_mem": 1.0
    }],
    "protocol": "cpuset+v1"            // provenance，禁止混口径
  }]
}
```

- v1 由 `code/faasenv/profiles.py` 从 MANIFEST + opsweep_native + import_ms + alpha 表**自动汇总生成**，
  生成器落盘 provenance；缺口按 §6 补测清单重测后重建该文件。

## 3. 服务时间模型（v1 = 查表 + 插值，可升级 surrogate）

```
t_service(core, mem, n) = t1(n) / spd(core, n) / f_mem(mem, n)
  t1(n)        = 内部点：跨实测工作点 log 插值；外推(n∉[n_lo,n_hi])：t1(n0)·(n/n0)^alpha_time
  spd(core, n) = 由 t1/t2/t4 实测曲线插值（对数核内插；t2 实测优先）
  f_mem        = min(1, (mem/512)/core)          （CPU 份额节流因子）
OOM   : rss(n) = 内部点 log 插值；外推才乘 (n/n0)^alpha_mem > mem_mb → 请求失败
cold  : t_cold = t_service + init_ms              （首个请求或 TTL 过期后）
warm TTL: 600s（CALO default_ttl_sec 对齐）
```
> 修订（v1.1）：内部点**不再叠加 alpha 缩放**（此前实现同时 log 插值又乘 `(n/n0)^alpha`，
> 造成约等于工作点比例的放大 + 浮点导致实测点被判为内部点；见 `calib_quality.py` env 路径检查）。
> alpha_time/alpha_mem 仅用于**外推**。质量评估：`code/measure/calib_quality.py`。

升级路线：v2 用 LightGBM 重校准替换查表（误差 gate：warm ≤13.9%，超则止损修口径）。

### 3.1 噪声注入（v1.2 = 按真机标定，`faasenv/noise.py`）

为使"在线探测"有信息价值，**标定真值不直接进入仿真**，而是对名义模型施加乘性噪声：

```
t_service = t_nominal · D_env · d_cfg · ε_req          （均为 LogNormal 乘子）
rss       = rss_nominal · N_rss
init_ms   = init_nominal · N_init
  D_env : 共享环境漂移，episode 内**分段常数、阶跃突变**（每步 hazard=0.05，期望 ~3 次/64 步）
  d_cfg : 每 (episode,cfg) 隐变量（sub-core 份额等），**需探该档**才能估计
  ε_req : 每请求 i.i.d.（不可约），探测靠**平均**（k 次 → 方差 ↓1/k）
```

参数来源（可写进论文，非人为假设）：
- `σ_req` ← `results/calib/calib_quality.json::functions[name].noise_cv_{median,max}`（同 session 重复噪声）
- `σ_env` ← 同文件 `xsess_{median,max}`（跨 session 漂移）
- `σ_cfg` ← `results/realtime/ow_mem_check.json` sub-core 偏差（mem<512 附加 `SIG_CFG_SUBCORE=0.20`，否则 base 0.03）
- `σ_rss/σ_init` ← 兜底 0.05 / 0.10

档位：`noise ∈ {none, median, worst}`；默认 **median**，`worst` 仅敏感性。
信息模型（决策 §10）：探**任一档**可揭示**共享 `D_env`**，`d_cfg` **须探该档**。
snapshot/restore 覆盖噪声 rng 与 `D_env/d_cfg` 状态，保证 `probe()`/oracle 复原精确。

## 4. State（观测空间，Try-1 共 48 维，Box）

| 分量 | 维 | 内容 |
|---|---|---|
| static_hotpath | 31 | **HPOG 子集A**：scalar(3)+ops(16)+scale(5)+inter(7)，源码解析、零探测、z-score 归一（`faasenv/hpog_encoder.py`） |
| operating_point | 1 | log n |
| load | 3 | qps、trend、burst（CALO load 特征子集） |
| history | 5 | mean_lat、mean_cost、success_rate、cold_rate、var_lat |
| current_config | 8 | core one-hot(3) + mem one-hot(4) + log timeout |

> 修订（Try-1）：static 通道由"标定真值(t1/spd4/rss/init/alpha)"改为 **HPOG 代码结构**，
> 修复**答案泄漏**；删除旧版 `dynamic_dataflow`（其 v1 实现是 n one-hot，既非 data-flow 又泄漏 n）。
> dynamic data-flow 待真机 trace 采集后再定（方向决策 #6）。

## 5. Episode / 动态 / 奖励

- Episode：64 步 × 5s 窗口；轨迹在 reset 时一次性预抽样（`_precompute`），
  每步到达数 ~ Poisson(λ_t)，n 由 workload 驱动。
- 决策时可见性：`env.peek()` 返回当前步 {lam, n, arrivals}（请求元数据）；
  策略经 `act(obs, peek)` 获取，禁止读取同请求执行后 trace（方向决策 #6）。
- 负载 pattern：`sine / spike / decay / random`（faas-sim 语义），同时驱动 λ_t 与 n 档位。
- 实例：单实例池，并发槽 = c_eff；槽满排队（窗口内 FIFO）；无实例或 TTL 过期 → cold。
- 奖励（v1.1：显式加入 availability；旧版 success 只作 sla 门槛，导致"便宜地失败"不被惩罚）：
  ```
  r = 0.35·latency_score + 0.25·cost_score + 0.10·sla_score + 0.30·availability_score
      − 0.05·switch − 0.05·adaptation
  latency_score      = 1 − min(mean_lat_ms/3000, 1)
  cost_score         = 1 − min(cost/1e-4, 1)         # Lambda 式 GB·s 计费（CALO 公式）
  sla_score          = 1 if p95 < 500ms and success_rate > 0.5 else 0
  availability_score = success_rate                   # 已失败请求比例的显式惩罚项
  switch             : 本步换配置；adaptation : 负载突变后连续 2 步未调整
  probe              : 本步内的在线探测次数 × 0.01（仅 BO 类策略；PPO 0 探测不受影响）
  ```
- 指标落盘：每步 `{t, arrivals, n, action, mean_lat, p95, cost, success_rate, cold_rate, reward}`。

## 6. 标定缺口 → 补测清单（不阻塞构建）

| 缺口 | 影响 | 补测 |
|---|---|---|
| 公开层部分函数 init_ms 缺失 | cold 延迟用 corpus 均值 | 真机 `make coldstart` 扩到公开层 |
| t2 仅 probe 层实测 | 公开层 t2 为插值 | coresweep 扩公开层 |
| n 档位粗（small/large 两桶） | alpha 估计精度 | opsweep 加中桶/重复点 |
| rss 仅 t1/t4 两点 | alpha_mem 精度 | 随 opsweep 顺带补 |

## 7. 冒烟测试（`make smoke`，通过 = 仅跑通不判胜负）

1. 随机选 3 函数 × 4 pattern × seed{0,1,2}：reset/step 全程无异常
2. 每步指标齐全（latency/cost/success/cold/reward），reward 有限
3. 同 seed 结果逐字节一致（可复现）
4. 输出 `results/smoke/smoke_report.json`（含 env 指纹：profiles hash + 代码 hash）

## 8. Gate 矩阵（Phase-2，本 spec 只定接口）

Try-1（干净版）：变体 `load_only / static_only / n_only / static_n`（见 `faasenv/gym_adapter.py`）。
policies 接口：`act(obs, info) -> action_id`。
基线：`random / provider_default / greedy / greedy_full（单步真实枚举，非上界） /
bo_online（GP-EI，输入仅 (n,lam)，每步预算 B，探测计成本）`。
PPO（SB3）经 `.venv-gate` 接入；多训练 seed 聚合成 mean±std。
