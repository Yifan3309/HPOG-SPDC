#!/usr/bin/env python3
"""Build the resource/performance table (paper Table V + SM Table S8).

Per function, per session (seed): history vs provider default vs BO.
  Delta R    = history - baseline (reward units, paired within session)
  Delta lat  = history - BO mean latency (ms; negative = history faster)
  cost       = history USD per request, reconstructed as
               mem/1024 * min(lat, timeout) / 1000 * 1.66667e-5

Usage
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/real_perf_table.py --tag m2
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/real_perf_table.py   # frozen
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
TARIFF = 1.66667e-5


def load(fn, tag=""):
    name = f"ow_c_{tag + '_' if tag else ''}{fn}_sine.json"
    d = json.load(open(os.path.join(REAL, name)))
    rows = d["rows"]
    block = d["windows"] * len({r["policy"] for r in rows})
    for i, r in enumerate(rows):
        if "session" not in r:
            r["session"] = i // block
    return d, rows


def cost_per_req(r):
    lat = r.get("mean_lat_ms")
    if not lat:
        return 0.0
    return ((r["mem"] / 1024.0) * (min(float(lat), r["timeout"] * 1000.0) / 1000.0) * TARIFF)


def build(fn, rows, windows):
    by = {}
    for r in rows:
        by.setdefault((r["session"], r["t"]), {})[r["policy"]] = r
    per_seed = {}
    for s in sorted({k[0] for k in by}):
        keys = [k for k in by if k[0] == s]
        hist = [by[k]["history_correct"] for k in keys if "history_correct" in by[k]]
        dfn = [by[k]["provider_default"] for k in keys if "provider_default" in by[k]]
        bo = [by[k]["bo_online"] for k in keys if "bo_online" in by[k]]
        if not (hist and dfn):
            continue
        r_hist = st.mean(x["reward"] for x in hist)
        r_def = st.mean(x["reward"] for x in dfn)
        r_bo = st.mean(x["reward"] for x in bo) if bo else None

        def paired(a_pol, b_pol, key):
            out = []
            for k in keys:
                a, b = by[k].get(a_pol), by[k].get(b_pol)
                if not a or not b or not a.get(key) or not b.get(key):
                    continue
                if (b.get("success") or 0) <= 0.5:
                    continue
                out.append(a[key] - b[key])
            return st.mean(out) if out else None
        lat_hist = st.mean(x["mean_lat_ms"] for x in hist if x.get("mean_lat_ms"))
        lat_bo = (st.mean(x["mean_lat_ms"] for x in bo
                          if x.get("mean_lat_ms") and (x.get("success") or 0) > 0.5)
                  if bo else None)
        def p95(xs):
            v = [x.get("p95_lat_ms") for x in xs if x.get("p95_lat_ms")]
            return st.mean(v) if v else None

        p95_hist, p95_def = p95(hist), p95(dfn)
        p95_bo = p95([x for x in bo if (x.get("success") or 0) > 0.5]) if bo else None
        per_seed[str(s)] = {
            "r_hist": r_hist, "r_def": r_def, "r_bo": r_bo,
            "p95_hist": p95_hist, "p95_def": p95_def, "p95_bo": p95_bo,
            "dp95_def": paired("history_correct", "provider_default", "p95_lat_ms"),
            "dp95_bo": paired("history_correct", "bo_online", "p95_lat_ms"),
            "dR_def": r_hist - r_def,
            "dR_bo": (r_hist - r_bo) if r_bo is not None else None,
            "lat_hist": lat_hist, "lat_bo": lat_bo,
            "dlat_bo": paired("history_correct", "bo_online", "mean_lat_ms"),
            "succ_hist": st.mean(x["success"] for x in hist),
            "cost_hist": st.mean(cost_per_req(x) for x in hist),
            "mem_hist": st.mean(x["mem"] for x in hist),
        }
    if not per_seed:
        return None

    def agg(k, f=st.mean):
        vals = [v[k] for v in per_seed.values() if v.get(k) is not None]
        return f(vals) if vals else None

    def mn(k):
        vals = [v[k] for v in per_seed.values() if v.get(k) is not None]
        return min(vals) if vals else None

    def mx(k):
        vals = [v[k] for v in per_seed.values() if v.get(k) is not None]
        return max(vals) if vals else None

    return {"short": SHORT[fn], "per_seed": per_seed,
            "dR_def_mean": agg("dR_def"), "dR_def_min": mn("dR_def"), "dR_def_max": mx("dR_def"),
            "dR_bo_mean": agg("dR_bo"), "dR_bo_min": mn("dR_bo"), "dR_bo_max": mx("dR_bo"),
            "dlat_bo_mean": agg("dlat_bo"),
            "p95_hist_mean": agg("p95_hist"),
            "dp95_def_mean": agg("dp95_def"), "dp95_def_min": mn("dp95_def"),
            "dp95_def_max": mx("dp95_def"),
            "dp95_bo_mean": agg("dp95_bo"), "dp95_bo_min": mn("dp95_bo"),
            "dp95_bo_max": mx("dp95_bo"),
            "cost_hist_mean": agg("cost_hist"), "succ_hist": agg("succ_hist")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(ROOT, "results", "paper", "real_perf_table.json")
    if a.tag and not a.out:
        out = os.path.join(ROOT, "results", "paper", f"real_perf_table_{a.tag}.json")
    res = {"meta": {"source": f"results/realtime/ow_c_*{a.tag}_sine.json",
                    "pairing": "within (function, session)",
                    "seeds": "session index",
                    "note": "Delta R = history - baseline (paired within session); "
                            "Delta lat / Delta p95 are paired differences history - baseline "
                            "over windows where both policies succeeded (negative = history "
                            "faster); cost = history USD per request, reconstructed from "
                            "mem x mean latency x tariff"},
           "per_function": {}}
    print(f"{'function':24} {'dR_def':>8} {'dR_bo':>8} {'dlat_bo':>9} {'dp95_def':>9} "
          f"{'dp95_bo':>9} {'cost':>10} {'mem':>6}")
    for fn in FUNCS:
        d, rows = load(fn, a.tag)
        e = build(fn, rows, d["windows"])
        if not e:
            print(f"{fn:24} (no history rows)")
            continue
        res["per_function"][fn] = e
        dod = e["dR_def_mean"]
        dbo = e["dR_bo_mean"]
        dl = e["dlat_bo_mean"]
        def fm(v, spec):
            return format(v, spec) if isinstance(v, (int, float)) else "---"

        print(f"{fn:24} {fm(e['dR_def_mean'], '+8.3f')} {fm(e['dR_bo_mean'], '+8.3f')} "
              f"{fm(e['dlat_bo_mean'], '+9.0f')} {fm(e.get('dp95_def_mean'), '+9.0f')} "
              f"{fm(e.get('dp95_bo_mean'), '+9.0f')} {e['cost_hist_mean']:10.2e} "
              f"{st.mean(v['mem_hist'] for v in e['per_seed'].values()):6.0f}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("写盘:", out)


if __name__ == "__main__":
    main()
