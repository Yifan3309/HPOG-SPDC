#!/usr/bin/env python3
"""从冻结的真机结果构建 (函数, 会话, 窗口, 配置) → reward 的 cell 表。

目的：决策规则修正后，用**已实测的响应格**重放策略，而不是重跑整轮实验。
前提（已用重复格验证）：同一 (fn, session, t, mem, timeout) 的实测 reward
与"哪个策略选了它"基本无关（中位极差 0.002–0.03）。

用法
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/build_cell_table.py
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/build_cell_table.py --check

输出
    results/paper/cell_table.json
"""
import argparse
import collections
import glob
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DEFAULT_INPUTS = [
    os.path.join(ROOT, "results/realtime/ow_c_*_sine.json"),
    os.path.join(ROOT, "results/ext/realtime/bo_pair/ow_c_*_sine.json"),
    os.path.join(ROOT, "results/ext/realtime/shadow/ow_c_*_sine.json"),
    os.path.join(ROOT, "results/ext/realtime_k3/ow_residual_*_sine.json"),
]
OUT = os.path.join(ROOT, "results/paper/cell_table.json")


def _session(r, idx, windows):
    s = r.get("session")
    return s if s is not None else idx // max(windows, 1)


def load_rows(patterns):
    rows = []
    files = []
    for pat in patterns:
        files += sorted(glob.glob(pat))
    for f in files:
        d = json.load(open(f))
        fn = d.get("function")
        if not fn:
            continue
        windows = int(d.get("windows", 8) or 8)
        seen = collections.Counter()
        for r in d.get("rows", []):
            if r.get("mean_lat_ms") is None or r.get("reward") is None:
                continue
            p = r.get("policy", "")
            i = seen[p]
            seen[p] += 1
            r = dict(r)
            r["_fn"] = fn
            r["_session"] = _session(r, i, windows)
            r["_file"] = os.path.basename(f)
            rows.append(r)
    return rows, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=DEFAULT_INPUTS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--check", action="store_true", help="只打印重复格极差，不写文件")
    a = ap.parse_args()

    rows, files = load_rows(a.inputs)
    if not rows:
        raise SystemExit("没有可用行")

    cell = collections.defaultdict(list)
    load = {}
    mism = 0
    for r in rows:
        k = f"{r['_fn']}|{r['_session']}|{r['t']}|{r['mem']}|{r['timeout']}"
        cell[k].append(r)
        lk = f"{r['_fn']}|{r['_session']}|{r['t']}"
        n_lam = (round(float(r["n"]), 6), round(float(r["lam"]), 6), int(r["arrivals"]))
        if lk in load and load[lk] != n_lam:
            mism += 1
        load[lk] = n_lam

    dup = {k: v for k, v in cell.items() if len(v) > 1}
    spreads = [max(x["reward"] for x in v) - min(x["reward"] for x in v) for v in dup.values()]

    out = {"schema_version": 1,
           "note": "cell = (function, session, window, mem, timeout); reward is measured reward_of()",
           "files": [os.path.basename(f) for f in files],
           "cells": {}, "load": {}}
    for k, v in sorted(cell.items()):
        out["cells"][k] = {
            "reward": round(st.mean(x["reward"] for x in v), 6),
            "reward_min": round(min(x["reward"] for x in v), 6),
            "reward_max": round(max(x["reward"] for x in v), 6),
            "n_obs": len(v),
            "policies": sorted({x.get("policy", "") for x in v}),
            "mean_lat_ms": round(st.mean(x["mean_lat_ms"] for x in v), 3),
            "success": round(st.mean(x["success"] for x in v), 4),
            "cold": round(st.mean(x["cold"] for x in v), 4),
        }
    for k, v in sorted(load.items()):
        out["load"][k] = {"n": v[0], "lam": v[1], "arrivals": v[2]}

    print(f"rows={len(rows)} files={len(files)} cells={len(cell)} multi_obs={len(dup)} "
          f"load_mismatch={mism}")
    if spreads:
        print(f"duplicate-cell reward spread: median={st.median(spreads):.4f} "
              f"p90={sorted(spreads)[int(0.9 * (len(spreads) - 1))]:.4f} max={max(spreads):.4f}")
    per_fn = collections.Counter(k.split("|")[0] for k in cell)
    print("cells per function:", dict(sorted(per_fn.items())))
    if a.check:
        return 0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("写盘:", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
