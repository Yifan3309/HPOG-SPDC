# HPOG-SPDC · serverless_exp

> 校准静态先验 + 条件性在线探测，用于细粒度 Serverless 函数资源配置。
> 对应论文 *When Does Probing Pay? Calibrated Static Priors for Fine-Grained Serverless Provisioning*。

本仓库包含两类内容：

1. **资源画像数据集与测量工具链**：用源码静态特征预测函数的资源需求形态，
   并给出可复现的测量协议、数据集与验证套件。
2. **论文方法与实验代码（HPOG-SPDC）**：31 维热路径算子图（HPOG）静态特征、
   随机森林静态先验、历史残差校正、条件性在线探测，以及仿真与真机 OpenWhisk 实验。

> 本仓库**自依赖**：全部代码、协议、数据集、验证都在仓库内，不依赖任何外部项目。
> 第三方语料由 `scripts/fetch_corpora.sh` 按版本锁定拉取（**不随仓库分发**，见 `CORPORA.lock`）。

## 依赖

| 文件 | 用途 | 装法 |
| :--- | :--- | :--- |
| `requirements-container.txt` | **测量镜像**（我们的驱动 + 入选目标源码的 import） | `make image` 自动装 |
| `requirements.txt` | **宿主侧**，**只有跑 `code/eval/` 分类评估才需要** | `pip install -r requirements.txt` |

**测量 · 数据集构建 · 验证全部是纯标准库** —— 不装任何包即可跑通 `make fetch && make measure && make dataset && make validate`。
只有复现论文的分类结果（`code/eval/run_profile_baselines.py`）需要 numpy + scikit-learn。

版本一致性：`make freeze` 会把当前镜像的精确版本导出到 `requirements-container.lock.txt`。

## 快速开始

```bash
make check      # 自依赖检查（无外部路径 / 无未声明依赖）
make fetch      # 拉取公开语料（XFBench / FunctionBench / SeBS，版本锁定）
make image      # 构建测量镜像
make retest     # test-retest 多轮测量（默认 3 轮）
make dataset    # 构建数据集制品
make validate   # 三层验证
make smoke      # 仿真环境冒烟（docs/ENV_SPEC.md：仅跑通不判胜负）
```

只想先看看有什么：

```bash
python3 code/targets.py                    # 目标清单（四类语料）
python3 code/measure/run_all.py --list     # 同上，含工作点
python3 code/measure/run_all.py --dry-run  # 只打印 docker 命令，不执行、不落盘
```

## 论文方法与实验入口

| 部分 | 入口 |
| :--- | :--- |
| HPOG 31 维静态特征 | `code/hpog/`、`code/features.py` |
| 策略 / 仿真环境 | `code/policies/`、`code/sim/`、`code/faasenv/` |
| 仿真实验（gate / RL-probe / 残差 PPO / 探测矩阵） | `code/experiments/`（`run_gate.py`、`run_rl_probe.py`、`run_rl_residual.py`、`run_sim_probe_matrix.py` 等） |
| 真机 OpenWhisk 评测与适配 | `code/realtime/`（策略评测、配对分析、残差适配） |
| 论文级分析脚本（消融/标定归因/预算与计费/盈亏平衡/威胁实验/replay） | `code/eval/` |
| 动机分析（为什么先校准、再稀疏 probe） | `motivation_analysis/README.md` |
| 协议与规范 | `docs/PROTOCOL.md`、`docs/SELECTION.md`、`docs/ENV_SPEC.md` |

论文相关 `make` 目标（详见 `make help`）：

```bash
make preflight        # PPO 仿真前预备检查（标定/环境/依赖/gate）
make gate             # Phase-2 Gate：PPO 消融 + 基线（QUICK=1 冒烟）
make prior            # 静态先验基线
make rl-probe         # 仿真 RL probing
make rl-residual      # 仿真残差 PPO
make train-residual   # 训练迁移用残差 PPO
make paired           # 真机配对分析
make real-residual    # 真机残差策略评测
```

## 为什么需要这个数据集

同一函数的资源标签会随**测量口径**改变：`--cpus`（CFS 配额）让表观核加速虚高
（同一 CNN：9.1× vs cpuset 4.45×），线程超额订阅也会虚高（7.93× → 4.48×）。
现有工作常在不同口径下打标签、并在**单一工作点**上评估 —— 两者都会让结论不可比。

本数据集的做法：**只承认一种口径**（cpuset + 钉线程），**工作点随标签一起报告**，
并**量化标签本身的稳定性**（test-retest 翻转率）。

## 目录

```
code/
  paths.py            路径约定（所有脚本统一引用）
  targets.py          基准目标清单 —— 单一真相源（四类语料）
  features.py         源码 → 特征向量
  hpog/               热路径算子图（HPOG）31 维静态特征抽取（纯标准库）
  gnn/                静态特征/图相关基线
  drivers/            容器内测量驱动（通用 / XFBench / SeBS / 对象存储桩）
  measure/run_all.py  统一测量入口（含 test-retest）
  eval/               论文级分析脚本（消融、标定归因、探测预算/计费、盈亏平衡、
                      性能表、威胁实验、replay、profile 基线等）
  experiments/        仿真实验入口（preflight / gate / RL-probe / 残差 PPO / 探测矩阵）
  realtime/           OpenWhisk 真机评测与适配器
  policies/           策略实现
  sim/                仿真环境
  faasenv/            FaaS 环境抽象
probes/               自造合成微探针（辅助层）
corpora/              第三方语料（fetch，不入库）
results/              实验产物（本地为主，部分冻结结果入库）
  raw/                原始测量（逐条追加，可断点续跑；不入库）
dataset/              数据集构建与验证（build.py / validate.py）
docs/
  PROTOCOL.md         测量协议
  SELECTION.md        语料入选/排除及理由
  ENV_SPEC.md         仿真环境规范
motivation_analysis/  动机分析（脚本与 README 入库；notes/results/figures 本地保留）
scripts/              辅助脚本（语料拉取、环境检查、OpenWhisk 启动等）
docker/Dockerfile     测量镜像（依赖全部钉版本）
```

以下路径**仅本地保留、不入库**（见 `.gitignore`）：`corpora/`、`results/raw/`、
`paper_workspace/`（论文正文与投稿材料）、`motivation_analysis/{notes,results,figures,logs,paper_drafts}/`、
`TOPIC.md`、`RESEARCH_DIRECTION.md`、`AGENTS.md`、`web_search/`、`archive/`。

## 数据集

`make dataset` 产出三个文件：

| 文件 | 内容 |
| :--- | :--- |
| `dataset/MANIFEST.json` | 主制品：每函数的来源语料 · 协议 · 工作点 · 标签 · **provenance** · test-retest 记录 |
| `dataset/functions.csv` | 人工查阅 |
| `dataset/labels.json` | 下游直接可读 |

⚠️ 数据集里的 `core` 字段指 **vCPU（逻辑 CPU）**，不是物理核 —— 见 `docs/PROTOCOL.md`。

**分层**：所有条目带 `corpus` 字段 —— `xfbench` / `functionbench` / `sebs` 为**公开层**，
`probe` 为**合成辅助层**。论文主结论只用公开层。

### 每行只有一个工作点（核心纪律）

历史上（含本项目早期版本）存在一种**隐蔽错误**：两个轴在不同工作点测量 ——
例如某函数 core 标签在 n=500 时测、mem 标签在 n=1500 时测，而记录里只写 n=1500。
那一行看起来正常，实际两个标签来自不同的输入规模。

本数据集**强制每行只有一个 `n`，两个轴都在该 `n` 上测**（由 `code/measure/run_all.py` 的实现保证）。
`dataset/validate.py` 的 L1 会校验这一点。

## 验证

```bash
python3 dataset/validate.py           # 需要数据集
python3 dataset/validate.py --ow <真机参考.json>   # 额外跑外部效度
```

| 层 | 内容 |
| :--- | :--- |
| L1 结构 | provenance 完整 · 路径存在 · 标签与数字自洽 · 协议单一 |
| L2 可靠性 | **test-retest 标签翻转率** · 边界带 · 信噪比 |
| L3 外部效度 | 与真机 OpenWhisk 实测的 core 判定一致性 |

## 真机核验（可选）

真机部分核验两件事：**多核判定的可迁移性** 与 **冷启动 init 的构成**。

**前提**：Java 11、Docker、可访问 GitHub（首次拉源码）。

```bash
# ── 首次：准备平台 ─────────────────────────────
make ow-setup     # 拉取 OpenWhisk 源码（--depth 1）
make ow-up        # 启动单机 standalone（前台；首次触发 gradle 构建，数分钟）
                  # 另开一个终端 ↓
make ow-check     # 探通，应打印  python runtime = python:3.11

# ── 跑两个真机实验（会自动补 numpy 的 runtime 镜像）──
make real         # 多核缩放：真机 vs 离线判定一致率
make coldstart    # 冷启动：真机 init vs 离线 import_ms
```

> `ow-setup` 只在源码不存在时克隆；`make ow-up` 是**前台**进程，请单独开终端或在 screen 里跑。

**口径说明（结论需同时声明）**：离线用 **cgroup 级 CPU 绑定**控制核数，
而 serverless 平台通常**只按 CPU 份额调度、不提供 vCPU 级控制**，
故实机通过**限制并行线程数**来测同一问题。⇒ **两者只能比较判定，不能比较数值。**

**结果落盘**：`results/realtime/{ow_scaling,ow_coldstart}.json`（增量，可续跑）。

## 自依赖

本仓库**不依赖任何外部项目**：全部代码、探针、协议、数据集构建与验证都在仓库内。
`make check` 会扫描：硬编码外部路径 · 未在 `requirements*.txt` 声明的依赖 · 文档里的过时目录引用。

第三方语料是唯一的例外，由 `CORPORA.lock` 锁定版本、`scripts/fetch_corpora.sh` 获取。

## 许可

本项目代码（`code/`、`probes/`、脚本、文档）采用 Apache-2.0（见 `LICENSE`）。
第三方语料**不随仓库分发**，其许可见 `docs/SELECTION.md`；请遵守各自许可。
