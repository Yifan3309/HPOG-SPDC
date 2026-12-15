#!/usr/bin/env python3
"""M1 — real OpenWhisk k-sweep (appendix-grade evidence).

For each function and k in {0,1,2,4}, run a random-order prober that spends
exactly k probes per window, on the same arrival trajectory.  k=0 is the
calibrated history baseline (prior order, no probe).

Records per window:
  reward, success, mean/p95 latency, failures, cold starts,
  probes/deploys in the window, probe wall time, deploy API time,
  and a separate per-probe event log (latency/success/wall/deploy time).

Outputs (only under motivation_analysis/):
  results/m1_k_sweep.jsonl      one row per window
  results/m1_k_sweep_summary.json

Note: reward uses p95 (same as code/realtime/ow_policy_eval.py::reward_of).
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "code", "realtime"))

import numpy as np  # noqa: E402
import ow_policy_eval as O  # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402
from faasenv.static_prior import StaticPrior  # noqa: E402

PROFILES = {p["name"]: FunctionProfile(p) for p in O.load_profiles()}


def p95(lats):
    if not lats:
        return None
    s = sorted(lats)
    i = max(0, min(len(s) - 1, int(round(0.95 * (len(s) - 1)))))
    return s[i]


def lat_ref_of(fp, sm, n_hi):
    ref = SimpleNamespace(core=4, mem_mb=512, timeout_s=900)
    return max(3000.0, 2.5 * sm.service_ms(fp, ref, n_hi))


def safe_name(s):
    return re.sub(r"[^a-zA-Z0-9_-]", "_", s)


def run_one(fn, k, session, args, fh):
    fp = PROFILES[fn]
    sm = ServiceModel({fn: fp})
    spec = O.FUNCS[fn]
    prior = StaticPrior.fit(exclude={fn})
    n_lo = int(spec.get("n_lo", fp.n_lo))
    n_hi = int(spec.get("n_hi", fp.n_hi))
    lr = lat_ref_of(fp, sm, n_hi)
    act = f"motm1_{safe_name(fn)}_k{k}_s{session}"

    O.deploy(act, spec, 256, 60)
    O.invoke(act, spec["event"](n_lo))  # warmup
    last = {"cfg": (256, 60)}
    order = "prior" if k == 0 else "random"
    spdc = O.RealSPDC(fp, sm, prior, act, spec, budget=k, probe_reps=1,
                      order=order, lat_ref=lr, force_probe_every=1)
    wl = O.RealWorkload(args.pattern, n_lo, n_hi, seed=session)
    hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0}
    probe_events = []

    def probe_fn(mem, to, nn):
        t_dep = time.perf_counter()
        O.deploy(act, spec, mem, to)
        dep_ms = (time.perf_counter() - t_dep) * 1000.0
        spdc.deploy_count += 1
        last["cfg"] = (mem, to)
        ev = spec["event"](nn)
        t0 = time.perf_counter()
        w, dur, cold, ok = O.invoke(act, ev)
        wall = (time.perf_counter() - t0) * 1000.0
        lat = (dur if dur is not None else w) if ok else None
        probe_events.append({
            "mem": mem, "timeout_s": to, "n": float(nn),
            "probe_lat_ms": round(lat, 1) if lat is not None else None,
            "ok": bool(ok), "cold": bool(cold),
            "wall_ms": round(wall, 1), "deploy_ms": round(dep_ms, 1),
        })
        return lat, (1.0 if ok else 0.0), wall

    try:
        for t in range(args.windows):
            lam, n, arrivals = wl.window(t)
            p0, d0 = spdc.probe_invocations, spdc.deploy_count
            pr0 = len(probe_events)

            mem, to = spdc.choose(n, lam, hist, probe_fn)
            if (mem, to) != last["cfg"]:
                O.deploy(act, spec, mem, to)
                spdc.deploy_count += 1
                last["cfg"] = (mem, to)

            ev = spec["event"](n)
            if arrivals > 0:
                with ThreadPoolExecutor(max_workers=min(arrivals, 16)) as ex:
                    res = list(ex.map(lambda _: O.invoke(act, ev), range(arrivals)))
            else:
                res = []
            lats = [(r[1] if r[1] is not None else r[0]) for r in res if r[3]]
            n_req = len(res)
            n_fail = sum(1 for r in res if not r[3])
            n_cold = sum(1 for r in res if r[2])
            cost = sum((mem / 1024.0) * (min((r[1] if r[1] is not None else r[0]),
                                             to * 1000.0) / 1000.0) * 1.66667e-5
                       for r in res if r[3])
            r = O.reward_of(lats, cost, n_req, n_fail, n_cold, lat_ref=lr)
            succ = ((n_req - n_fail) / n_req) if n_req else 1.0

            new_probes = probe_events[pr0:]
            row = {
                "function": fn, "k": k, "session": session, "t": t,
                "pattern": args.pattern, "lam": lam, "n": n, "arrivals": arrivals,
                "mem": mem, "timeout_s": to,
                "reward": round(r, 6), "success": round(succ, 4),
                "mean_lat_ms": round(float(np.mean(lats)), 1) if lats else None,
                "p95_lat_ms": round(p95(lats), 1) if lats else None,
                "n_req": n_req, "n_fail": n_fail, "n_cold": n_cold,
                "probes_win": spdc.probe_invocations - p0,
                "deploys_win": spdc.deploy_count - d0,
                "probe_wall_s_win": round(sum(e["wall_ms"] for e in new_probes) / 1000.0, 3),
                "deploy_api_ms_win": round(sum(e["deploy_ms"] for e in new_probes), 1),
                "probe_events": new_probes,
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            hist = {
                "lat": (sum(lats) / len(lats)) if lats else None,
                "cost": (cost / max(n_req, 1)) if n_req else 0.0,
                "succ": succ,
                "cold": (n_cold / max(n_req, 1)) if n_req else 0.0,
                "var": float(np.var(lats)) if len(lats) > 1 else 0.0,
                "valid": bool(lats),
            }
            print(f"  [{fn} k={k} s={session}] t={t} n={n:.0f} arr={arrivals} "
                  f"cfg=({mem},{to}) R={r:+.3f} succ={succ:.2f} "
                  f"p95={row['p95_lat_ms']} probes={row['probes_win']} "
                  f"deploys={row['deploys_win']}", flush=True)
    finally:
        O.wsk(["action", "delete", act], timeout=60)


def summarize(path):
    rows = [json.loads(x) for x in open(path) if x.strip()]
    out = {}
    for r in rows:
        key = f"{r['function']}|k={r['k']}"
        d = out.setdefault(key, {"function": r["function"], "k": r["k"],
                                 "n_windows": 0, "reward": [], "success": [],
                                 "p95": [], "probes": [], "deploys": []})
        d["n_windows"] += 1
        d["reward"].append(r["reward"])
        d["success"].append(r["success"])
        d["probes"].append(r["probes_win"])
        d["deploys"].append(r["deploys_win"])
        if r["p95_lat_ms"] is not None:
            d["p95"].append(r["p95_lat_ms"])
    for v in out.values():
        for f in ("reward", "success"):
            v[f] = round(float(np.mean(v[f])), 6)
        v["p95_lat_ms"] = round(float(np.mean(v["p95"])), 1) if v["p95"] else None
        v["probes_per_window"] = round(float(np.mean(v["probes"])), 3)
        v["deploys_per_window"] = round(float(np.mean(v["deploys"])), 3)
        for f in ("p95", "probes", "deploys"):
            v.pop(f, None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", nargs="*",
                    default=["xfb_text_encrypt", "xfb_multimedia_resnet", "fb_matmul"])
    ap.add_argument("--ks", nargs="*", type=int, default=[0, 1, 2, 4])
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--pattern", default="sine")
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(MA, "results"), exist_ok=True)
    out = os.path.join(MA, "results", f"m1_k_sweep_{args.tag}.jsonl")
    if args.dry_run:
        for fn in args.functions:
            spec = O.FUNCS[fn]
            fp = PROFILES[fn]
            print(fn, "n=", spec.get("n_lo", fp.n_lo), "..", spec.get("n_hi", fp.n_hi),
                  "ks=", args.ks, "sessions=", args.sessions, "windows=", args.windows)
        return

    t0 = time.time()
    with open(out, "w") as fh:
        for fn in args.functions:
            for k in args.ks:
                for s in range(args.sessions):
                    run_one(fn, k, s, args, fh)
    summ = summarize(out)
    sp = os.path.join(MA, "results", f"m1_k_sweep_{args.tag}_summary.json")
    json.dump(summ, open(sp, "w"), indent=1)
    print(f"\nwrote {os.path.relpath(out, ROOT)} and {os.path.relpath(sp, ROOT)}"
          f" in {time.time() - t0:.0f}s")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
