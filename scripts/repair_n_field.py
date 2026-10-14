"""修复被 event-bug 污染的记录。

背景：`targets.py` 里探针的 event 曾写成忽略传入 n 的 lambda，
导致标定改了 `t.n`、event 却仍用设计 n ⇒ **测量值有效，但记录里的 n 标错了**。

处理：
  - corpus=probe 且 n != n_designed → 把 n 改回 n_designed（真实使用的值）
  - corpus=functionbench → **删除**（event 曾写死为 spec(1)，整条作废，需重测）
"""
import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import RESULTS                             # noqa: E402

RAW = os.path.join(RESULTS, "measurements.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    recs = []
    for line in open(RAW):
        try:
            recs.append(json.loads(line))
        except Exception:
            pass

    fixed = dropped = 0
    out = []
    for r in recs:
        if r.get("corpus") == "functionbench" and not r.get("error"):
            dropped += 1
            continue
        if (r.get("corpus") == "probe" and not r.get("error")
                and r.get("n") != r.get("n_designed") and r.get("n_designed")):
            r["n"] = r["n_designed"]
            r["n_repaired"] = True
            fixed += 1
        out.append(r)

    print(f"记录 {len(recs)}｜n 字段修复 {fixed}｜删除 FunctionBench {dropped}｜保留 {len(out)}")
    if a.dry_run:
        print("--dry-run，未改动")
        return 0
    shutil.copy(RAW, RAW + ".bak2")
    tmp = RAW + ".tmp"
    with open(tmp, "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, RAW)
    print(f"已写盘（备份 {RAW}.bak2）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
