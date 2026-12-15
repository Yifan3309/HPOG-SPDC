# AWS 可移植函数短名单（M1 扩展用）

约束（用户要求）：后期能方便地部署到 AWS Lambda。
- 单文件 handler；依赖 = 纯 Python / NumPy / Pillow / PyCryptodome 级；
- zip 解压 < 250 MB（目标 < 50 MB），无 GPU、无 VPC、无 S3/DB、无外网；
- 不依赖 SnapStart / Provisioned Concurrency 才能测冷启动；
- 冷启动测量用 `UpdateFunctionConfiguration` 强制新环境（免费额度内）。

## 1. 直接可用（OpenWhisk FUNCS 已有 action，无需写 builder）

| 函数 | 依赖 | multi | RSS | init | AWS 打包 | 角色 |
|---|---|---:|---:|---:|---|---|
| `np_dot` | NumPy | 3.20 | 87.8 MB | ~305 ms | zip（NumPy ~15 MB） | core-sensitive 控制 |
| `py_sort` | 纯 Python | 1.015 | 97.9 MB | ~102 ms | zip 极小 | flat 控制 |
| `py_loop` | 纯 Python | 1.07 | 11.5 MB | ~101 ms | zip 极小 | 低内存 flat |
| `np_matmul` | NumPy | — | — | — | zip | 备用 |
| `np_einsum` | NumPy | 1.005 | 85.1 MB | — | zip | flat numpy |

注意：这些目前**没有** `dataset/calib/profiles.json` 条目；要跑 `RealSPDC` 必须先标定
（`code/measure/run_opsweep.py`，3–5 个 n × cores 1/4），再写 `results/profiles_extra.json`。

## 2. 需写 builder，但 AWS 友好

| 函数 | 依赖 | multi | RSS | AWS 打包 | 角色 |
|---|---|---:|---:|---|---|
| `fb_pyaes` | `pyaes`（纯 Python） | 0.983 | 11.4 MB | zip 极小 | CPU-insensitive / 低内存 |
| `sebs_311_compression` | zlib + SeBS storage 桩 | 1.115 | 12.5 MB | zip 小；本地输入 | flat / I/O 轻 |
| `sebs_210_thumbnailer` | Pillow + storage 桩 | 0.729 | 18.6 MB | zip ~5 MB；本地图片 | memory-bound，低 RSS |
| `fb_float_operation` | 纯 Python | 1.015 | 11.5 MB | zip 极小 | flat 控制 |

## 3. 明确排除（不适合 AWS 免费额度/zip）

- `xfb_multimedia_resnet`：onnxruntime + 模型 ~200 MB，需容器镜像；保留在 OpenWhisk 主实验，
  不作为扩展函数。
- `fb_face_detection`：OpenCV + 视频/模型资产，容器镜像。
- `xfb_*graph*` / `sebs_pagerank` / `sebs_mst`：可能引入 networkx/igraph 与外部数据。

## 4. 建议的最小扩展集（3 个，覆盖不同 regime）

1. **`np_dot`**：core-sensitive（multi 3.2），AWS zip 最省事 → 检验"prior 对 CPU 缩放失准"。
2. **`fb_pyaes`**：CPU-insensitive、低 RSS、失败便宜 → 检验 $k^*=0$ 的 flat 情形。
3. **`sebs_210_thumbnailer`**：memory-bound、低 RSS（18.6 MB）→ 检验"低内存 probe 便宜"，
   与 resnet 的 OOM 形成对照。

备选：`py_sort`（零依赖对照）、`sebs_311_compression`。

## 5. 落地步骤（dense4 跑完后）

1. `run_opsweep.py --only np_dot fb_pyaes sebs_210_thumbnailer`（Docker cpuset，3–5 n × cores 1/4）。
2. 把标定结果转成 `FunctionProfile`，写 `motivation_analysis/results/profiles_extra.json`。
3. 在 `code/realtime/ow_actions.py` 加 `fb_pyaes` / `thumbnailer` 的 builder；
   在 `ow_policy_eval.py` 的 `FUNCS` 加条目（只加不改既有）。
4. 跑 `m1_k_sweep.py --functions np_dot fb_pyaes sebs_210_thumbnailer --ks 0 1 4 --sessions 2`。
5. AWS 臂只测 probe 成本（M4），函数用同样三个，zip 部署，避免容器。

## 6. 成本估计

- 标定：每个函数 ~10–20 分钟 Docker cpuset。
- 真机 k-sweep：每个函数 × k=4 × 2 sessions × 8 窗 ≈ 25–40 分钟。
- AWS 臂：3 函数 × 30 次配置变更，远低于免费额度（见 PLAN §M4）。
