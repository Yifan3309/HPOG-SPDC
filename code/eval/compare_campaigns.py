#!/usr/bin/env python3
"""Compare the frozen campaign with a new campaign (per function, per policy).

Usage
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/compare_campaigns.py --tag m2
"""
import argparse
import json
import os
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL = os.path.join(ROOT, "results", "realtime")
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]
SHORT = {"fb_matmul": "matmul", "fb_face_detection": "face",
         "sebs_110_dynamic_html": "sebs", "xfb_text_encrypt": "encrypt",
         "xfb_multimedia_resnet": "resnet"}


def load(fn, tag):
    name = f"ow_c_{tag + '_' if tag else ''}{fn}_sine.json"
    path = os.path.join(REAL, name)
    if not os.path.exists(path):
        return None
    return json.load(open(path))["rows"]


def means(rows):
    out = {}
    for p in sorted({r["policy"] for r in rows}):
        rs = [r for r in rows if r["policy"] == p]
        out[p] = (st.mean(r["reward"] for r in rs), len(rs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="m2")
    a = ap.parse_args()
    tot_new, tot_old = {}, {}
    for fn in FUNCS:
        o, n = load(fn, ""), load(fn, a.tag)
        if not n:
            print(f"{fn:24} (new campaign missing)")
            continue
        mo, mn = means(o or []), means(n)
        print(f"\n{fn}  (old rows={len(o) if o else 0}, new rows={len(n)})")
        for p in sorted(set(mo) | set(mn)):
            ov, nv = mo.get(p, (None, 0)), mn.get(p, (None, 0))
            d = (nv[0] - ov[0]) if (ov[0] is not None and nv[0] is not None) else None
            print(f"  {p:18} old={ov[0] if ov[0] is None else f'{ov[0]:.3f}'} "
                  f"new={nv[0] if nv[0] is None else f'{nv[0]:.3f}'} "
                  f"delta={'---' if d is None else f'{d:+.3f}'}")
            if ov[0] is not None:
                tot_old.setdefault(p, []).append(ov[0])
            if nv[0] is not None:
                tot_new.setdefault(p, []).append(nv[0])
    print("\n===== five-function means =====")
    for p in sorted(set(tot_old) | set(tot_new)):
        o = st.mean(tot_old[p]) if tot_old.get(p) else None
        n = st.mean(tot_new[p]) if tot_new.get(p) else None
        print(f"  {p:18} old={o if o is None else f'{o:.4f}'} "
              f"new={n if n is None else f'{n:.4f}'} "
              f"delta={'---' if (o is None or n is None) else f'{n - o:+.4f}'}")


if __name__ == "__main__":
    main()
