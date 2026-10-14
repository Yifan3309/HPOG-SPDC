"""清掉需要重测的记录，让下一轮 run_all 重跑它们。

删除两类：
  1. error 记录（跑失败）
  2. low_signal 记录（t@1 < 20ms，core 标签是噪声）—— 新版 run_all 会**自动升 n 标定**

用法：
    python3 scripts/retry_low_quality.py --dry-run     # 只看会删多少
    python3 scripts/retry_low_quality.py              # 真删（原文件备份为 .bak）
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import RESULTS                             # noqa: E402
from targets import all_targets                       # noqa: E402

RAW = os.path.join(RESULTS, "measurements.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(RAW):
        print(f"没有 {RAW}")
        return 1
    recs = []
    for line in open(RAW):
        try:
            recs.append(json.loads(line))
        except Exception:
            pass

    # 当前目标定义的设计工作点（用于识别"用错 n 测出来的陈旧记录"）
    cur_n = {t.name: t.n for t in all_targets()}

    def bad(r):
        if r.get("error") or r.get("low_signal"):
            return True
        # 陈旧：记录里的设计 n 与当前目标定义不符（例如曾经硬编码成 1）
        nd = r.get("n_designed")
        return nd is not None and r["name"] in cur_n and nd != cur_n[r["name"]]

    drop = [r for r in recs if bad(r)]
    keep = [r for r in recs if not bad(r)]
    by = {}
    for r in drop:
        by.setdefault(r["name"], 0)
        by[r["name"]] += 1

    stale = {r["name"] for r in recs if not r.get("error") and not r.get("low_signal")
             and r.get("n_designed") is not None and r["name"] in cur_n
             and r["n_designed"] != cur_n[r["name"]]}
    print(f"总记录 {len(recs)}｜保留 {len(keep)}｜待重测 {len(drop)}（涉及 {len(by)} 个函数）")
    if stale:
        print(f"  其中**陈旧记录**（用了错误的工作点）：{len(stale)} 个函数 → {sorted(stale)[:6]}")
    if by:
        print("  前 10 个:", ", ".join(sorted(by)[:10]))
    if a.dry_run:
        print("\n--dry-run，未改动")
        return 0

    shutil.copy(RAW, RAW + ".bak")
    tmp = RAW + ".tmp"
    with open(tmp, "w") as fh:
        for r in keep:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, RAW)
    print(f"\n已清理（备份 {RAW}.bak）—— 现在重跑 run_all 会重测这 {len(by)} 个函数")
    return 0


if __name__ == "__main__":
    sys.exit(main())
