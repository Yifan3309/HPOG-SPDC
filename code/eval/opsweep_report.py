"""汇总 operating-point sweep：**标签在自身工作点范围内翻转多少**。

输入：results/raw/opsweep.jsonl（code/measure/run_opsweep.py 产出）
输出：results/eval/opsweep_summary.json + 屏幕表

两个轴分别判：
    core = t1/t4 ≥ 1.3        mem = max(rss1, rss4) ≥ 128 MB
并**同时报两份**：全部点 / 剔除低信号点（t1 < 20 ms，噪声主导）。

用法：python3 code/eval/opsweep_report.py
"""
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import RESULTS, ROOT                      # noqa: E402

RAW = os.path.join(RESULTS, "opsweep.jsonl")
OUT = os.path.join(ROOT, "results", "eval", "opsweep_summary.json")
TH_CORE, TH_MEM = 1.3, 128.0
PUBLIC = ("xfb_", "fb_", "sebs_")


def label(x, axis):
    if axis == "core":
        return x["multi"] is not None and x["multi"] >= TH_CORE
    return max(x["rss1_mb"], x["rss4_mb"]) >= TH_MEM


def series(x, axis):
    return round(x["multi"], 3) if axis == "core" else round(max(x["rss1_mb"], x["rss4_mb"]), 1)


def main():
    if not os.path.exists(RAW):
        print(f"缺 {RAW}"); return 1
    rows = [json.loads(l) for l in open(RAW) if l.strip()]
    bad = sum(1 for r in rows if r.get("error"))
    rows = [r for r in rows if not r.get("error") and "label_core" in r]

    by = defaultdict(dict)
    for r in rows:
        by[r["name"]][str(r["op"])] = r

    out = {"n_points": len(rows), "n_error": bad, "thresholds": {"core": TH_CORE, "mem": TH_MEM},
           "axes": {}}
    for axis in ("core", "mem"):
        res = {}
        for scope in ("public", "probe"):
            for drop_low in (False, True):
                n = flip = 0
                flips = []
                for name, ops in by.items():
                    is_pub = name.startswith(PUBLIC)
                    if is_pub != (scope == "public"):
                        continue
                    o = sorted((x for x in ops.values()
                                if not (drop_low and x.get("low_signal"))),
                               key=lambda x: (x["op_kind"], x["op"]))
                    if len(o) < 2:
                        continue
                    n += 1
                    labs = {label(x, axis) for x in o}
                    if len(labs) > 1:
                        flip += 1
                        flips.append({"name": name, "series": [series(x, axis) for x in o],
                                      "ops": [str(x["op"]) for x in o],
                                      "low_signal_any": any(x.get("low_signal") for x in o)})
                key = f"{scope}{'_clean' if drop_low else '_all'}"
                res[key] = {"functions_ge2_ops": n, "flipping": flip,
                            "rate": (round(flip / n, 4) if n else None), "flips": flips}
        out["axes"][axis] = res

    n_low = sum(1 for r in rows if r.get("low_signal"))
    out["low_signal"] = {"count": n_low, "total": len(rows),
                         "by_corpus": {c: [sum(1 for r in rows if r["corpus"] == c and r.get("low_signal")),
                                           sum(1 for r in rows if r["corpus"] == c)]
                                       for c in sorted({r["corpus"] for r in rows})}}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    print(f"测量点 {len(rows)}（报错 {bad}）｜低信号 {n_low}/{len(rows)} = {100*n_low/max(len(rows),1):.0f}%")
    for c, (a, b) in out["low_signal"]["by_corpus"].items():
        print(f"    {c:14s} {a}/{b}")
    print()
    print(f"{'axis':6s} {'scope':16s} {'fns':>5s} {'flip':>5s} {'rate':>7s}")
    for axis in ("core", "mem"):
        for k, v in out["axes"][axis].items():
            r = v["rate"]
            print(f"{axis:6s} {k:16s} {v['functions_ge2_ops']:>5d} {v['flipping']:>5d} "
                  f"{(r if r is not None else float('nan')):>7.3f}")
    print("\n翻转的函数（overall，含 op 序列）:")
    for axis in ("core", "mem"):
        for k, v in out["axes"][axis].items():
            for f in v["flips"]:
                print(f"  [{axis}/{k}] {f['name']:30s} {list(zip(f['ops'], f['series']))}")
    print(f"\n写盘: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
