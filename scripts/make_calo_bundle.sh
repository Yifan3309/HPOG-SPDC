#!/usr/bin/env bash
# 把「CALO + 我们的适配 + 标定 + 探针 + HPOG」打成**一个** tar，拷到服务器上跑。
#
# 用法：bash ~/serverless_exp/scripts/make_calo_bundle.sh [输出目录]
# 产出：<输出目录>/calo_bundle_<日期>.tgz  （不含 .venv / .git / outputs）
set -euo pipefail
SRC="$HOME/serverless"
EXP="$HOME/serverless_exp"
OUT="${1:-$HOME}"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
D="$STAGE/serverless"

mkdir -p "$D/corpora" "$D/serverless_exp/code/realtime" "$D/serverless_exp/code/hpog" \
         "$D/serverless_exp/results/realtime/calibration" "$D/serverless_exp/scripts"

# ① 打过补丁的 CALO（排除 venv/git/outputs/缓存）
rsync -a --exclude '.venv' --exclude '.git' --exclude '__pycache__' \
      --exclude 'outputs' --exclude '*.pyc' \
      "$SRC/corpora/calo/" "$D/corpora/calo/"

# ② 我们的探针 + HPOG
rsync -a --exclude '__pycache__' "$EXP/probes/" "$D/serverless_exp/probes/"
cp "$EXP/code/features.py" "$D/serverless_exp/code/"
rsync -a --exclude '__pycache__' "$EXP/code/hpog/" "$D/serverless_exp/code/hpog/"

# ③ 真机标定（**唯一机器相关**的数据）—— 服务器若自己重标定可换掉
rsync -a "$EXP/results/realtime/calibration/x64/" \
      "$D/serverless_exp/results/realtime/calibration/x64/"

# ④ 脚本
for f in patch_calo.py patch_calo_m4.py ow_calibrate.py fit_calo_surrogates.py; do
  [ -f "$EXP/code/realtime/$f" ] && cp "$EXP/code/realtime/$f" "$D/serverless_exp/code/realtime/"
done
cp "$EXP/scripts/make_calo_bundle.sh" "$D/serverless_exp/scripts/" 2>/dev/null || true
[ -f "$D/corpora/calo/run_parallel.sh" ] || cp "$SRC/corpora/calo/run_parallel.sh" "$D/corpora/calo/" 2>/dev/null || true

TAG="$(date +%Y%m%d_%H%M)"
TARBALL="$OUT/calo_bundle_$TAG.tgz"
tar czf "$TARBALL" -C "$STAGE" serverless
echo "打包完成: $TARBALL  ($(du -h "$TARBALL" | cut -f1))"
echo
echo "拷到服务器："
echo "  scp -P <端口> $TARBALL <user>@<host>:~/"
