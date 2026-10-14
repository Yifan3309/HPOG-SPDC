# 语料入选与排除

入选条件（全部满足才进数据集）：

1. **单函数入口** —— 驱动可直接调用（`main` / `handler` / `user_function`）
2. **离线可跑** —— 无网络、无外部 DB、无缺失二进制
3. **工作点可声明** —— 输入规模可控，能把 t@1 调进可测窗口
4. **两轴可测** —— cpuset 的 `multi` 与 `maxrss` 都能拿到
5. **输入可固定** —— 确定性或固定种子

## 入选

| 语料 | 数量 | 说明 |
| :--- | ---: | :--- |
| **XFBench** | 39 | `functions/*/*/` 中有 `samples/` 的全部（adapter: `code/drivers/xfbench_adapter.py`） |
| **FunctionBench** | 9 | openwhisk/cpu-memory 下的 9 个；重函数走 `driver_res2.py` 的本地对象存储桩 |
| **SeBS** | 7 | 见下 |
| **合成探针** | 126 | 本项目自造（`probes/`），**辅助层，主结论不用** |

### SeBS 的 15 个里为什么只有 7 个

| benchmark | 判定 | 原因 |
| :--- | :--- | :--- |
| 501.graph-pagerank / 502.graph-mst / 503.graph-bfs | ✅ 入选 | 纯计算 |
| 110.dynamic-html | ✅ 入选 | 纯计算（模板渲染） |
| 010.sleep | ✅ 入选（对照） | 不消费资源，作负对照 |
| 210.thumbnailer | ✅ 入选 | 需 storage；用 `driver_sebs.py` 的本地桩 + `scripts/make_sebs_data.py` 造图 |
| 311.compression | ✅ 入选 | 同上，造目录 |
| 220.video-processing | ❌ | 依赖仓库内 `ffmpeg` 二进制，上游未提供 → 破条件 2 |
| 411.image-recognition | ❌ | 需 `torch` + 预训练权重（数百 MB）→ 破条件 2 |
| 504.dna-visualisation | ❌ | 需 `squiggle` 包（非标准依赖）→ 破条件 2 |
| 020.network-benchmark / 040.server-reply / 120.uploader | ❌ | 需真实网络对端 → 破条件 2（且标签会随对端变化，不是函数属性） |
| 130.crud-api | ❌ | 需 MongoDB → 破条件 2 |
| 030.clock-synchronization | ❌ | 需网络时钟源 → 破条件 2 |

## 排除（整类）

| 语料 | 原因 |
| :--- | :--- |
| **deathstarbench** | 微服务（gRPC 多进程、跨容器），不是 serverless 单函数 → 破条件 1 |
| **sebs-flow** | 工作流步骤编排，非独立函数（且与 sebs 重复）→ 破条件 1 |
| **calo / aws-lambda-power-tuning / performance-archetypes** | 分析工具/论文代码，不是函数语料 → 破条件 1 |
| **FaaSConf** | 发布的是 trace（真实工作流测量）+ MARL 代码，不是可直接测量的函数 → 破条件 1 |
| **serverlessbench** | 13 个 Testcase 多为测试框架；仅 `Testcase1/alu.py`、`Testcase6/Fn/Python/func.py` 是真单函数入口 → **待评估**（下一步：验其依赖是否满足条件 2） |

## 已知兼容补丁（不改计算逻辑）

| 函数 | 问题 | 处理 |
| :--- | :--- | :--- |
| `fb_model_training` | 用 `from sklearn.externals import joblib`，该别名在 **sklearn ≥0.24 已被移除** | `driver_res2.py` 里把真 `joblib` 挂回该命名空间（等价于旧版转发）。**函数源码一行未改**，测量的是同一份计算 |

> 原则：**只补环境，不改代码**。若某函数必须改源码才能跑，则按条件 2 排除，
> 并在上表登记原因 —— 不允许为了"跑得通"而改动被测函数。

## 语料获取

上游仓库**不入库**（体积 + 许可），由 `scripts/fetch_corpora.sh` 按 `CORPORA.lock` 的 commit 拉取：

| 语料 | 上游 | 许可 |
| :--- | :--- | :--- |
| XFBench | github.com/dream-lab/XFBench | ⚠️ 上游未见 LICENSE —— 发布前需确认，本项目不分发其文件 |
| FunctionBench | github.com/ddps-lab/serverless-faas-workbench | 见其 LICENSE |
| SeBS | github.com/spcl/serverless-benchmarks | 见其 LICENSE.md |
