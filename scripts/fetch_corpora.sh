#!/usr/bin/env bash
# 拉取第三方语料到 corpora/（**不入库**，只固定版本与校验）。
#
# 为什么不分发语料：XFBench/FunctionBench 体积大（合计 ~680 MB），且
#   - XFBench 未见 LICENSE 文件（许可不明 ⇒ 不宜再分发）
#   - 三者均为第三方作品，各自许可不同
# ⇒ 本项目只发布"版本锁定 + 校验"，由使用者自行获取。
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
LOCK="$ROOT/CORPORA.lock"

get_commit() { python3 -c "import json,sys;print(json.load(open('$LOCK'))['corpora']['$1']['commit'])"; }
get_url()    { python3 -c "import json,sys;print(json.load(open('$LOCK'))['corpora']['$1']['url'])"; }

fetch() {
  local key="$1" dest="$2" url commit
  url="$(get_url "$key")"; commit="$(get_commit "$key")"

  # 情形 A：已是 git 仓库 → 校验 commit
  if [ -d "$dest/.git" ]; then
    echo "[=] $key 已是 git 仓库，校验 commit…"
    have="$(git -C "$dest" rev-parse HEAD)"
    [ "$have" = "$commit" ] && { echo "    ✓ 版本一致"; return 0; }
    echo "    ✗ 期望 $commit，实为 $have —— 请手动处理（不自动改动已有目录）"; return 1
  fi

  # 情形 B：目录已存在但不是 git（例如从别处**拷来的子集**）→ 按关键文件哈希校验
  if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
    echo "[=] $key 已存在（非 git，视为拷贝来的子集），按关键文件哈希校验…"
    python3 - "$key" <<'PYEOF'
import hashlib, json, os, sys
key = sys.argv[1]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lock = json.load(open(os.path.join(root, "CORPORA.lock")))
spot = lock.get("spot_sha256_16", {})
ok = miss = 0
for rel, want in spot.items():
    if not rel.startswith(key + "/"):
        continue
    p = os.path.join(root, "corpora", rel)
    if not os.path.exists(p):
        print(f"    - 跳过（不存在）{rel}"); continue
    have = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    if have == want:
        ok += 1
    else:
        miss += 1
        print(f"    ✗ 哈希不符 {rel}：期望 {want} 实为 {have}")
print(f"    {'✓' if miss == 0 else '✗'} 关键文件校验：{ok} 通过 / {miss} 不符")
sys.exit(0 if miss == 0 else 1)
PYEOF
    return $?
  fi

  # 情形 C：全新 → clone 并切到锁定 commit
  echo "[+] clone $key → $dest"
  mkdir -p "$(dirname "$dest")"
  git clone --quiet "$url" "$dest"
  git -C "$dest" checkout --quiet "$commit"
  echo "    ✓ $commit"
}

echo "== 拉取第三方语料（版本锁定见 CORPORA.lock）=="
fetch xfbench      corpora/xfbench
fetch functionbench corpora/functionbench
fetch sebs         corpora/sebs

echo
echo "== 生成 SeBS 测试数据（benchmarks-data 上游为空）=="
python3 scripts/make_sebs_data.py

echo
echo "== 自检：基准目标发现 =="
python3 code/targets.py
