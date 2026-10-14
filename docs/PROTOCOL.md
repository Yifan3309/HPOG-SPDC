# 测量协议

## 为什么要"锁协议"

同一函数的资源标签会随**测量口径**改变：

- `--cpus`（CFS 配额）会让表观核加速**虚高**（同一 CNN 函数：配额口径 9.1× vs cpuset 4.45×）；
- 线程超额订阅同样会虚高（不钉线程 7.93× → 钉住后 4.48×）。

因此本数据集**只承认一种口径**：**cpuset + 钉线程**。

## 两轴定义

```
core : --cpuset-cpus=0   （1 核）  → t1
       --cpuset-cpus=0-3 （4 核）  → t4
       multi = t1 / t4  ≥ 1.3  ⇒ core=1

mem  : max(1 核 RSS, 4 核 RSS) ≥ 128 MB ⇒ mem=1
```

### ⚠️ `core` 指的是 **vCPU（逻辑 CPU）**，不是物理核

本机（i7-14700HX，28 逻辑 / 14 物理）上，`--cpuset-cpus=0-3` 实际落在
**2 个物理核的 4 个超线程**上（`cpu0/1` 互为兄弟、`cpu2/3` 互为兄弟，见
`/sys/devices/system/cpu/cpu*/topology/thread_siblings_list`）。

- 字段名沿用 `core`（与历史数据兼容），**语义是 vCPU 轴**；
- 论文表述应写 **vCPU / logical CPU**，不要写 "physical cores"；
- 这对 serverless 反而更贴切：平台分配的单位就是 vCPU，而 vCPU 通常就是超线程；
- ⇒ **换机器必须重新描述**：不同机器 `0-3` 映射到的物理核数可能不同，这是 Threats 的必写项。

- 线程一律钉死：`OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` / `ORT_NUM_THREADS` = 核数
- `mem` 与核数无关（已交叉验证：同一函数 1 核 1.595 vs 4 核 1.592），任一配置的 RSS 都可用
- 每次测量前有 warmup（丢弃），再取 `REPS` 次的**中位数**

## 工作点

`n` 是函数的输入规模，**必须随标签一起报告** —— 单个标签脱离工作点无意义。

**每行只能有一个 `n`**：core 与 mem 两个标签**必须在同一个 n 上测**。
反例（历史版本曾出现）：core 取自一次 n=500 的扫描、mem 取自另一次 n=1500 的扫描，
记录里却只写 1500 —— 该行两轴工作点不一致，数值不可解释。
探针的 `n` 取 `probes/probe_sizes.json`；公开语料的 `n` 由 `code/targets.py` 固定。

## 两种测量后端

| 后端 | 绑核方式 | 隔离 | 何时用 |
| :--- | :--- | :--- | :--- |
| `docker`（默认） | `--cpuset-cpus`（cgroup） | 容器（网络关、镜像固定依赖） | 有 docker 的机器 |
| `native` | `taskset -c`（CPU 亲和性） | 无容器 | **无 docker 的机器**（如 AutoDL 实例） |

启动：`BACKEND=native PY=<解释器> python3 code/measure/run_all.py`

**两者指标定义完全相同**（同一批 driver、同样钉线程、同样取 `wall`/`maxrss`），差异只在绑核机制：

- `taskset` 只设 CPU 亲和性；cgroup `cpuset` 还限制 NUMA 内存节点
- `native` 无容器隔离（共享宿主文件系统/命名空间）

⇒ **同一数据集必须只用一种后端**（`measurements.jsonl` 的每条记录带 `backend` 字段，混用会被发现）。
因为本数据集是**全量重测**，只要全程统一即自洽 —— 论文须在协议章节写明用的是哪一种。

## 容器

```
docker run --rm --network none --cpuset-cpus=<掩码> \
  -e OMP_NUM_THREADS=<核数> ... \
  -v <ROOT>:/work -w /work sc-probe:base python <driver> ...
```

- `--network none`：测量不依赖网络（网络型函数因此被排除，见 SELECTION）
- 镜像依赖全部钉版本（`docker/Dockerfile`）

## 验证（三层，见 `dataset/validate.py`）

| 层 | 内容 |
| :--- | :--- |
| **L1 结构** | provenance 完整 · 路径存在 · 标签与数字自洽 · 无重复 · 协议单一 |
| **L2 可靠性** | **test-retest 标签翻转率** · 边界带（`multi∈[1.15,1.45]`、`rss∈[100,160]MB`）· 信噪比（`t@1<20ms`） |
| **L3 外部效度** | 与真机（OpenWhisk）实测的 core 判定一致性 |

**L2 是重点**：阈值附近的标签天生脆弱，翻转率与边界带规模必须与数据集**一起报告**，不能藏。
