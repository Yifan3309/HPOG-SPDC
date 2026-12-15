#!/usr/bin/env python3
"""Print completion of a real-machine campaign (per function x session x policy).

Usage
    ./.venv-gate/bin/python motivation_analysis/scripts/m2_status.py m2
    ./.venv-gate/bin/python motivation_analysis/scripts/m2_status.py "" --policies ...
"""
import argparse
import glob
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default="m2")
    ap.add_argument("--windows", type=int, default=8)
    a = ap.parse_args()
    tag = a.tag
    print(f"campaign tag={tag or '(frozen)'}  windows={a.windows}\n")
    total_units = done_units = 0
    for fn in FUNCS:
        name = f"ow_c_{tag + '_' if tag else ''}{fn}_sine.json"
        path = os.path.join(ROOT, "results", "realtime", name)
        if not os.path.exists(path):
            print(f"{fn:24} -- no file")
            continue
        d = json.load(open(path))
        rows = d.get("rows", [])
        pols = d.get("policies") or sorted({r["policy"] for r in rows})
        sess = sorted({r.get("session", 0) for r in rows})
        mark = []
        for s in range(d.get("sessions", 3)):
            cells = []
            for p in pols:
                n = sum(1 for r in rows if r.get("session") == s and r.get("policy") == p)
                cells.append("o" if n >= a.windows else ("." if n == 0 else str(n)))
                total_units += 1
                done_units += 1 if n >= a.windows else 0
            mark.append(f"s{s}[" + "".join(cells) + "]")
        print(f"{fn:24} {' '.join(mark)}   rows={len(rows)}")
    print(f"\npolicies legend: {pols if 'pols' in dir() and pols else '?'}")
    if total_units:
        print(f"progress: {done_units}/{total_units} policy-sessions complete "
              f"({100.0 * done_units / total_units:.0f}%)")


if __name__ == "__main__":
    main()
