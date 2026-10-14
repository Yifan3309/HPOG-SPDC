#!/usr/bin/env bash
# 在**无 docker** 的机器上准备原生测量环境（如 AutoDL 实例）。
#
# 原生后端用 taskset 绑核替代 cgroup cpuset，指标定义不变 —— 见 docs/PROTOCOL.md。
# 依赖装进独立 conda 环境，不污染 base。
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
ENVNAME="${ENVNAME:-scprobe}"
PYVER="${PYVER:-3.11}"
# AutoDL 等国内机器建议走镜像；海外机器留空即可
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "== 1/4 检查前提 =="
command -v conda >/dev/null || { echo "✗ 找不到 conda"; exit 1; }
command -v taskset >/dev/null || { echo "✗ 找不到 taskset（util-linux）→ 原生绑核不可用"; exit 1; }
nproc
echo "  CPU 核数 = $(nproc)（协议需要 ≥4）"

echo "== 2/4 建环境 $ENVNAME (python $PYVER) =="
if conda env list | awk '{print $1}' | grep -qx "$ENVNAME"; then
  echo "  已存在，跳过创建"
else
  conda create -y -n "$ENVNAME" "python=$PYVER"
fi

echo "== 3/4 装依赖（requirements-container.txt）=="
PY="$(conda run -n "$ENVNAME" which python)"
echo "  解释器: $PY"
"$PY" -m pip install --upgrade pip -q -i "$PIP_INDEX"
"$PY" -m pip install -q -i "$PIP_INDEX" -r "$ROOT/requirements-container.txt"

echo "== 4/4 校验关键 import =="
"$PY" - <<'PYEOF'
import importlib, sys
mods = ["numpy","scipy","pandas","sklearn","joblib","networkx","igraph",
        "PIL","cv2","onnxruntime","pyaes","chameleon","jinja2","six","cpuinfo",
        "requests","boto3"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m}: {type(e).__name__}")
print(f"  {len(mods)-len(bad)}/{len(mods)} 可用")
for b in bad:
    print("   ✗", b)
sys.exit(1 if bad else 0)
PYEOF

cat <<EOF

✓ 环境就绪。用法：

    conda activate $ENVNAME            # 或直接用下面这条
    BACKEND=native PY="$PY" REPS=3 python3 code/measure/run_all.py --dry-run --only fb_matmul

写进 ~/.bashrc 免得每次传 PY：
    echo 'export BACKEND=native' >> ~/.bashrc
    echo 'export PY="$PY"' >> ~/.bashrc
EOF
