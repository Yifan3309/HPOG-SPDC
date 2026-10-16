# 标定补测计划（ENV_SPEC §6 落地）

> 原则（RESEARCH_DIRECTION §2.9）：标定服从设计。env 只依赖 `dataset/calib/profiles.json`
> （由 `code/faasenv/profiles.py` 从仓库测量自动汇总）。下表是 v1 填充的缺口与补测项；
> 补测按 `docs/PROTOCOL.md` 口径（cpuset）执行，完成后重建 profiles.json 即可，**不改设计**。

## v1 填充来源（已自动汇总，provenance 在 profiles.json）

| 数据 | 来源 | 覆盖 |
|---|---|---|
| t1/t4/rss 逐工作点 | `results/raw/opsweep.jsonl`（**backend=docker 过滤**） | 代表性 5 函数池 |
| t2 | Amdahl 对数插值（session≥2 实测后自动替换） | 全部 |
| alpha_time | 历史 `ops_alpha_corrected.preview.json` | 7 op 实测，其余 1.0 |
| init_ms | `import_ms.json`（probe）+ `import_ms_public.json`（公开层） | 见补测 #1 |

**口径纪律**：契约只收 `backend=="docker"` 行（cpuset 单一口径）；native(taskset) 数据
（`opsweep_native_*.jsonl`）不进契约，留作对照。生成器有 assert 防污染。

**代表性 5 函数池**（`profiles.py::REPRESENTATIVE_POOL`，覆盖核×n 敏感性四象限）：

| 函数 | 象限 | 特征 |
|---|---|---|
| fb_matmul | 双敏感 | spd4 随 n 上升(1.8→3.4×) + 超线性增长 —— n 歧义性最强 |
| xfb_multimedia_resnet | 吃核不吃 n | spd4≈3.5–5.6×，t 平 |
| fb_face_detection | 吃核不吃 n + 重载 | ≈6s 恒定，timeout/成本压力 |
| xfb_text_encrypt | 吃 n 不吃核 | spd≈1，n 超线性(1.3→26s)，large 档 rss>1GB |
| sebs_110_dynamic_html | 轻量 web | spd≈1，n 线性，init 已实测 28ms |

## 补测清单（按优先级）

| # | 缺口 | 影响 | 补测方式 | 优先级 |
|---|---|---|---|---|
| 1 | 公开层函数 init_ms 缺失 | cold 延迟用 corpus 均值 | **主路线**：`code/measure/import_sweep.py`（docker 内 import 计时）；真机 `make coldstart` 只抽查核验 | **高**（P0 就绪） |
| 2 | t2 公开层无实测 | 2 核档靠插值 | **run_opsweep.py 已加 t2 档**（1/2/4 三核档），`--session 2` 重测（旧数据保留分层） | **高**（P0 就绪） |
| 3 | xfb 类 n 仅 3 桶 | alpha_time 精度 | res 类已有几何梯度 5 档；xfb 3 桶维持 | 中 |
| 4 | rss 只在 t1/t4 两点 | alpha_mem=1.0 近似 | 随 #2 顺带记录 | 低 |
| 5 | v2 surrogate（LightGBM） | 查表插值 → 模型泛化 | 复用 `code/realtime/fit_calo_surrogates.py`；误差 gate warm ≤13.9% | Phase-1.5 |
| 6 | mem 轴真机 profile | 验证 mem/512 份额映射假设 | **已对齐**：`patch_ow_config.py` 设 `user-memory=4096/user-cpus=8` → `cpuLimit=mem/512`（`ContainerFactory.scala:81-87`）。校验：`ow_mem_calibrate.py`（mem→核数反推对照，`make ow-mem`）；重标定：`ow_calibrate.py --memories 128 256 512 1024 --timeouts 60 300`（`make ow-calib`） | P1 |

### P1 mem 轴校验结论（`make ow-mem` → `results/realtime/ow_mem_check.json`，all_pass=true）

探针 × mem{128,256,512,1024} × timeout{60,300}，每点只统计**非冷**样本、用**函数自报耗时**做拟合。
关键：standalone 对 action 用 docker `--cpus`(CFS quota)，**不是 cpuset**；且 action 内 BLAS 线程数不受控。

| 探针 | 类型 | 现象 | 结论 |
|---|---|---|---|
| `py_loop`（纯 Python 单线程，O(n²)，n=2000） | single | t: 128=326, 256=169, 512=117, 1024=118ms（单调↓） | **sub-core 节流方向正确但次线性**：128/512=2.8×、256/512=1.4×（预测 4×/2×）→ `subcore_factor≈0.69/0.72` |
| `np_einsum`（numpy 单线程） | single | 128=158, 256=68, 512=69, 1024=66ms | 同上，`subcore_factor≈0.58/0.49` |
| `np_matmul`（BLAS 多线程） | confounded | 512=1088 → 1024=152ms（7× 假提速） | **核心缩放不可测**：BLAS 线程数随 host（28 核）而非 quota，与 `--cpus` 竞争 → 只作 DIAG，不判分 |

**落地结论**：
1. **mem→CPU 份额映射方向成立**（mem↓ → 变慢，单调）；`512` 常数作为"1 核基准"可用。
2. **sub-core 是次线性的**（实测惩罚约为 `1/c_eff` 的 0.5–0.8×）→ env 的 `service_ms=t/c_eff` 在 `c_eff<1`（mem=128/256）**高估惩罚 ~1.3–2×**（保守）。若研究涉及低内存档，考虑改 `t·c_eff^{-γ}`（γ≈0.4–0.7）并同步 ENV_SPEC §1。
3. **c_eff≥1 的核心缩放在 OW 上不可干净测量**（BLAS 线程 vs `--cpus` 配额混淆）→ 核心轴仍以离线 **cpuset** 标定（`profiles.json` t1/t2/t4）为准。

**脚本修复（本轮）**：`py_loop` 默认 n `2e6→2000`（原为 O(n²) 超时假数据）；warm 统计**过滤冷启动样本**并补测；改用**函数自报耗时**拟合；判据分 `single/multicore/confounded` 三类（`confounded` 不判分），新增 `subcore_factor`。

## P0 Docker 阶段跑批序列（已验证，可直接执行）

```bash
# 0. 前置：镜像在位（sc-probe:base, 1.22GB）
docker images sc-probe:base

# 1. t2 三核档重测 5 代表函数（~5-10 分钟；session=2 与旧数据分层）
python3 code/measure/run_opsweep.py --session 2 \
  --only fb_matmul fb_face_detection sebs_110_dynamic_html \
         xfb_multimedia_resnet xfb_text_encrypt

# 2. 离线 import_ms 扩公开层（~3 分钟）
python3 code/measure/import_sweep.py \
  --only fb_matmul fb_face_detection sebs_110_dynamic_html \
         xfb_multimedia_resnet xfb_text_encrypt

# 3. 重建契约 + 冒烟回归（必须全绿）
python3 -c "import sys; sys.path.insert(0,'code'); from faasenv.profiles import build_profiles_if_missing as b; print(b(force=True))"
make smoke
```

扩池：只改 `REPRESENTATIVE_POOL` 再跑上述序列；断点续跑由 session/名去重保证。

## 质量评估（`code/measure/calib_quality.py`，n_levels=3）—— 最新一轮

评估指标（完整性/噪声SEM/跨session复现/env n采样命中/n轴LOO诊断/env路径/alpha），产出
`results/calib/calib_quality.json`。**当前结论：对既定设计（n_levels=3）合格（FAIL=0，WARN=1）**。

| 指标 | 值 | 判定 |
|---|---|---|
| 完整性 | 5/5（init 全 measured、t2 全有、rss 有值、口径单一） | PASS |
| 噪声 SEM median（=CV/√n） | 1.02% | PASS |
| 噪声 SEM max*（排除亚 5ms） | 11.8%（resnet t4，多线程 ORT 抖动） | WARN |
| 跨 session 复现 median/max | 7.1% / 20.9% | PASS |
| **env n 采样命中实测点**（logdist） | 0.0013（≈精确命中） | PASS |
| env 路径（实现忠实度） | 0.00% | PASS |
| [诊断] n 轴 LOO median / max | 1.97% / 60.1%（sebs 阶跃） | 诊断量 |
| [诊断] per-rep CV max* | 31.1%（resnet t4） | 诊断量 |

**门禁口径修订（本轮）**：
1. 噪声门禁由 **per-rep CV** 改为 **SEM=CV/√n**（所报中位数估计量的不确定度）。原因：resnet 的
   onnxruntime 在本机生成 host-wide 线程池（stderr 报 `pthread_setaffinity_np failed`），
   cpuset=4 时线程争用 → per-rep CV 达 22–31%；但**中位数跨 session 稳**（t1 CV≈3–6%，
   t4 中位数 533–652，6.7%）。SEM 才是所存数值的真实误差。
2. n 轴 LOO 仍为诊断量：env 在 n_levels=3 下采样 `{n_lo,√(n_lo·n_hi),n_hi}`，池内 5 函数
   **全部精确命中实测点**，不触发 n 插值（详见下）。

**采样协议改进（本轮）**：
- **xfb 类**：adapter warmup 1→2（`XFB_WARMUP`），并增 reps 至 7（`REPS=7`）。
- **res 类**：`measure_point` 丢弃**首个冷容器样本**（页缓存/频率爬坡），有效 reps_res=4→3；
  低信号点 `fb_matmul/188` 的 CV 由 52%（含冷样本离群）降至 **4.4%**。

**alpha 实测（本轮）**：`profiles.py` 对 res 类（真实数值 n）从实测点**最小二乘拟合** `alpha_time/
alpha_mem`；xfb 类（名义档位 n）保持历史/缺省 1.0。拟合值：matmul 2.77/0.71、sebs 1.15/0.57、
face −0.01/−0.00。仅影响外推 n∉[n_lo,n_hi]（当前 n_levels=3 不触发）。

**关键数据发现**：`sebs_110_dynamic_html` 的 t(n) 在 **n≈80k 存在真实阶跃**（75000=27.7ms → 87500=77.5ms，
多 session/reps 稳定；疑来自 `random.sample`/模板内部阈值）→ 该段跨阶跃 log 插值天然失效（LOO 60%）。
非标定缺口；当前设计因精确命中而不受影响。

**仍待（进入更细 n 轨迹 / 扩池前）**：
1. `n_levels` 若 >3：需限制 n 采样落在实测点，或对 non-smooth 函数（sebs）分段建模
2. xfb 类 t4 多线程抖动：如需更低 SEM 可再增 reps，或限制 ORT intra-op 线程数（改测量环境需全量重测）
3. xfb 类 `alpha_time/alpha_mem` 未拟合（名义档位 n 不可外推，维持 1.0）

## 未来扩展：候选真机验证栈（microk8s + OpenFaaS，**非当前路线**）

**动机**：OpenWhisk standalone 对 action 用 docker `--cpus`（CFS quota），而我们的离线标定用
`--cpuset-cpus`（硬绑定）→ 口径不一致；CFS 对亚核/BLAS 负载次线性（见上 P1 结论）。
microk8s + OpenFaaS 可提供一个**可配 cpuset 的真机 FaaS 栈**，用于核心轴的同口径 L3 校验。

**机制（已核实）**：
- OpenFaaS 把函数 `requests/limits` 透传给 Kubernetes Pod（[OpenFaaS YAML](https://docs.openfaas.com/reference/yaml/)）。
- k8s 默认用 **CFS quota** 执行 CPU limit（与 docker `--cpus` 同机制，同样次线性）。
- kubelet `--cpu-manager-policy=static` 时：**Guaranteed QoS 且 CPU request 为整数**的容器获得
  **独占 CPU（cpuset 绑定）**；整数以下（如 `250m`）仍在 shared pool（CFS）。
  要求预留 CPU（`--reserved-cpus` 或 `--kube-reserved/--system-reserved` > 0），改策略需 drain
  + 删 `/var/lib/kubelet/cpu_manager_state` 重启 kubelet。
- microk8s 的 kubelet 参数可配置，故 `static` 可用。

**它能解决 / 不能解决**：
| | microk8s+OpenFaaS(static) | OpenWhisk(CFS, 现状) |
|---|---|---|
| 核心轴 vs 离线 cpuset | **一致**（整数核 cpuset） | 不一致（CFS quota） |
| BLAS 线程混淆 | 无（独占核） | 有（曾出现 7× 假提速） |
| **mem→CPU 耦合** | **无**（mem/CPU 独立旋钮） | 有（`c_eff=mem/512`） |
| 亚核 0.25/0.5 | **不可**（static 仅整数） | 有（CFS，次线性） |
| 冷启动/实例语义 | OpenFaaS watchdog / scale-from-zero（与 OW 不同） | OW warm TTL / 池 |

**结论**：换栈**不是修正 CFS**，而是**绕开**——代价是丢掉 `mem→CPU` 耦合（ENV_SPEC §1 前提），
且亚核不可测、引入新的平台差异（watchdog 开销 / 缩容冷启 / 调度），工作量天级。

**采用条件**：只有当研究把"平台"重新定义为 OpenFaaS/k8s（mem 轴退化为纯 OOM），或需要一个
**整数核 cpuset 的真机 L3 校验**时才采用。当前路线选 **A**：保留 OpenWhisk，承认 CFS 次线性是
真实平台行为（探针固定 `OPENBLAS_NUM_THREADS=1` + env 用 `γ≈0.6` 建模 sub-core）。

**PPO 开训前预备检查**：`make preflight`（`code/experiments/preflight.py`）→ 核标定契约/质量/
mem 轴/环境自检/PPO 依赖/gate 就绪，产出 `results/eval/preflight.json`。


