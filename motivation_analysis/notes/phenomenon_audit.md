# Phenomenon Audit — 论文声称的机制是否在真机发生

**目的**：只验证论文描述的现象是否真实、可测；不讨论 probe 的收益/性价比。
**范围**：OpenWhisk standalone，3 函数（encrypt / matmul / resnet），k∈{0,1,4}，
3 sessions × 8 窗 = 24 窗/格（首窗 t=0 单独处理）。
**数据**：
- `results/m1_k_sweep_dense4r.jsonl`（k=4，真机新跑）
- `results/realtime/ow_c_*_sine.json`（k=0/1，冻结主实验，seeds 0/1/2）
- `results/m1_combined.json`、`results/m2_failures.json`、`results/m3_price.json`
- 本文件数字由 `scripts/m_phenomena.py` 生成：`results/phenomenon_audit.json`

## 1. 论文声称的四个现象

论文原话（`01_intro.tex`、`10_discussion.tex:32-38`）：
> a probe changes a resource setting, which can trigger sandbox redeployment and cold-start jitter; a bad probe can select an OOM configuration or cause user-request failures.

| ID | 现象 | 观测口径 | 真机结果 | 判定 |
|---|---|---|---|---|
| P1 | probe 触发配置变更/重新部署 | deploys/window；probe 是否 cold | k=4：**4.7–4.9 deploys/窗**；**所有成功的 probe 都是 cold**（成功率 encrypt 100%、matmul 72%、resnet 34%） | ✅ |
| P2 | 冷启动溢出到用户请求 | 用户请求 cold share（t>0） | encrypt 0.0%→20.3%→21.3%；matmul 4.6%→11.6%→19.1%；resnet 0.0%→4.6%→13.0%（k=0/1/4） | ✅（暴露）；尾部方差待补 |
| P3 | 坏 probe 选中 OOM 配置 | probe 失败率；失败时 mem vs RSS | resnet **63/96** probe 失败（mem 128/256，RSS ~332–336）；matmul **27/96** 失败（mem 128，RSS ~244）；**全部 mem < RSS** | ✅ |
| P4 | 坏 probe 导致用户请求失败 | 整窗/部分失败窗口与失败请求数 | resnet k=1 **12/24 整窗失败、~353 请求**；k=4 3/24、95 请求。matmul k=1 **6 整窗 + 3 部分、~187 请求**；k=4 0 整窗 + 3 部分、14 请求 | ✅ |

## 2. 用户请求 cold share（t>0，排除启动窗）

| 函数 | k=0 | k=1 | k=4 |
|---|---:|---:|---:|
| encrypt | 0.0% | 20.3% | 21.3% |
| matmul | 4.6% | 11.6% | 19.1% |
| resnet | 0.0% | 4.6% | 13.0% |

- 首窗（t=0）单独更高（三函数合计，9 窗/格）：k=0/1/4 分别 43.8% / 32.0% / 23.5%。
  注意方向相反：probe 先把 sandbox 打热，所以首窗 cold share 反而下降；
  probe 的冷启动代价从第二窗开始显现。
- 按 deploys 分桶（t>0，混合三函数）：

| deploys/窗 | 窗口数 | cold share |
|---|---:|---:|
| 0 | 57 | **0.0%** |
| 1 | 66 | **12.7%** |
| 2–3 | 3 | 12.2%（样本少） |
| 4–5 | 63 | **17.8%** |

读法：只要窗口发生一次配置变更，用户请求 cold share 就从 0% 跳到 ~13–20%；
更多 deploy 只再增加几个百分点，且**形状随函数而异**（encrypt 饱和，matmul/resnet 上升）。
这是一个"阶跃 + 饱和"的代价，不是每 probe 线性累加。

## 3. 抖动幅度（probe 自身）

| 函数 | deploy API p50 | probe wall p50 | p95 | probe 失败率 |
|---|---:|---:|---:|---:|
| encrypt | 34 ms | 6.13 s | 19.82 s | 0% |
| matmul | 35 ms | 5.57 s | 16.91 s | 28% |
| resnet | 34 ms | 8.01 s | 13.57 s | 66% |

**结论**：抖动的量级在冷启动/执行（秒级），不在配置 API（毫秒级）。

## 4. 边界与反例（避免误读）

- **稠密 probe 仍然买质量**：k=4 在三个函数上都优于 k=1
  （+0.058 / +0.080 / +0.205，CI 排除 0，3 sessions 一致）。
  本审计只说明"副作用真实存在"，不是"稠密 probe 没收益"。
- **稠密不等于更不安全**：resnet 整窗失败 k=1 12 个 → k=4 3 个；
  matmul k=1 6 个整窗 → k=4 0 个整窗。
- **但 k=4 仍会失败**：resnet 有一次 4 个 probe 全失败，
  回退随机配置选中 128 MB，整窗失败（95 个请求）。
- **matmul 的两类失败要分开**：
  - probe 失败与 k=1 整窗失败在 **128 MB**（RSS ~244）→ **OOM**；
  - k=4 的 3 个部分失败窗口在 **256 MB**（RSS 87.7）→ 不是 OOM，更像过载/并发，
    需要 activation 日志确认。

## 5. 尚未观测 / 不能声称

- **k=0/1 的用户 p95**：冻结数据只有均值 + cold count；
  "尾部抖动"目前只能由 cold share 间接支持。
- **因果归因**：probe 执行与 config change 同时发生，
  尚未分离"是 probe 本身"还是"改配置"导致冷启动。
- **平台外推**：只有 OpenWhisk 单机；AWS/OpenFaaS 未测。

## 6. 与论文措辞的对应

- 可保留：probe 触发 redeploy / cold start；坏 probe 可导致 OOM 和用户请求失败。
- 需限定：把 "cold-start jitter" 写成 **cold-start exposure（阶跃/饱和）**，
  除非补到 k=0/1 的 p95。
- 可新增：冷启动代价对 k 不是线性的；第一次配置变更贡献主要份额，
  稠密 probe 的额外代价主要是执行时间与 OOM 暴露。

## 7. 复现

```bash
cd /home/fan/serverless_exp
.venv-gate/bin/python motivation_analysis/scripts/m_phenomena.py
```

输出 `results/phenomenon_audit.json` 并打印 §2/§3 表。

## 8. 下一步（尚未执行）

1. 受控注入：同配置 warm probe vs 改配置 probe vs 不 probe，
   测后续 3 个用户请求的 cold/latency/p95（分离因果）。
2. 重跑 k=0/1 一 session 并记录 p95（补尾部对比，约 10 分钟）。
