#!/usr/bin/env python3
"""Real-machine break-even probe price from the frozen result files.

The real reward excludes the probe price, so it is the same quantity as the
simulator's q0 (reward with the probe price removed).  The break-even price of
a probing policy against ``history_correct`` therefore follows the simulator
definition directly:

    lambda* = (reward_policy - reward_history) / probes_per_window

Two readings are reported:

  lambda_probe   charge one unit per probe event (the probe's own redeploy is
                 included in that unit);
  lambda_bundle  charge probes and the *extra* deployments relative to history
                 as separate events, i.e. divide by probes + extra deploys per
                 window (a conservative reading).

This is a first-order break-even at the observed probe count: it does not
re-run the policy under a priced reward, so it assumes the probe schedule would
not change if probing were charged.  That assumption is the same one the
simulator's break-even analysis makes.

Outputs: results/paper/real_breakeven.json

Usage:
    python3 code/eval/real_breakeven.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

MAIN = os.path.join(ROOT, "results", "paper", "real_main_paired.json")
RESID = os.path.join(ROOT, "results", "ext", "rl_residual_real_summary.json")
OUT = os.path.join(ROOT, "results", "paper", "real_breakeven.json")

WINDOWS_PER_EPISODE = 8.0
SIM_PROBE_PRICE = 0.01


def per_window(value_per_episode: float) -> float:
    return value_per_episode / WINDOWS_PER_EPISODE


def summarize(name, reward, hist_reward, probes_win, deploys_win, hist_deploys_win):
    delta = reward - hist_reward
    lam_probe = delta / probes_win if probes_win > 0 else None
    extra_deploys = max(deploys_win - hist_deploys_win, 0.0)
    denom = probes_win + extra_deploys
    lam_bundle = delta / denom if denom > 0 else None
    return {
        "name": name,
        "delta_vs_history": delta,
        "probes_per_window": probes_win,
        "deploys_per_window": deploys_win,
        "extra_deploys_per_window": extra_deploys,
        "lambda_probe": lam_probe,
        "lambda_bundle": lam_bundle,
        "ratio_to_sim_price": (lam_probe / SIM_PROBE_PRICE
                               if lam_probe is not None else None),
    }


def from_main():
    m = json.load(open(MAIN))
    out = {}
    for fn, f in m["functions"].items():
        hist = f["policies"]["history_correct"]
        hist_deploys = per_window(hist["deploys_per_ep"])
        rows = {}
        for pol in ("probe_random_order", "bo_online", "correct_probe"):
            if pol not in f["policies"]:
                continue
            p = f["policies"][pol]
            rows[pol] = summarize(
                pol, p["reward"], hist["reward"],
                p.get("probes_per_window", per_window(p.get("probes_per_ep", 0.0))),
                per_window(p.get("deploys_per_ep", 0.0)),
                hist_deploys,
            )
        out[fn] = rows
    return out


def from_residual():
    r = json.load(open(RESID))
    out = {}
    for fn, f in r["functions"].items():
        pols = f["policies"]
        hist = pols["history_correct"]
        hist_deploys = per_window(hist["deploys_per_ep"])
        p = pols["spdc_residual"]
        out[fn] = {"spdc_residual": summarize(
            "spdc_residual", p["reward"], hist["reward"],
            per_window(p.get("probes_per_ep", 0.0)),
            per_window(p.get("deploys_per_ep", 0.0)),
            hist_deploys,
        )}
    return out


def main():
    global MAIN, RESID, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default=MAIN)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--resid", default=RESID)
    a = ap.parse_args()
    MAIN, RESID, OUT = a.main, a.resid, a.out
    result = {
        "meta": {
            "definition": "lambda* = (reward_policy - reward_history) / probes_per_window",
            "why": ("the real reward excludes the probe price, so it is the "
                    "simulator's q0; the simulator break-even formula applies"),
            "windows_per_episode": WINDOWS_PER_EPISODE,
            "sim_probe_price": SIM_PROBE_PRICE,
            "caveat": ("first-order at the observed probe count; does not "
                       "re-run the policy under a priced reward"),
            "main_run": os.path.relpath(MAIN, ROOT),
            "residual_run": os.path.relpath(RESID, ROOT),
        },
        "main": from_main(),
        "residual": from_residual(),
    }
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    for fn, rows in result["main"].items():
        for pol, v in rows.items():
            if v["lambda_probe"] is not None:
                print(f"  {fn:26s} {pol:18s} d={v['delta_vs_history']:+.4f} "
                      f"pr/win={v['probes_per_window']:.2f} "
                      f"lambda*={v['lambda_probe']:+.4f} "
                      f"bundle={v['lambda_bundle']:+.4f}" if v["lambda_bundle"] is not None
                      else f"  {fn:26s} {pol:18s} no probes")
    for fn, rows in result["residual"].items():
        v = rows["spdc_residual"]
        if v["lambda_probe"] is not None:
            print(f"  {fn:26s} {'spdc_residual':18s} d={v['delta_vs_history']:+.4f} "
                  f"pr/win={v['probes_per_window']:.2f} "
                  f"lambda*={v['lambda_probe']:+.4f} bundle={v['lambda_bundle']:+.4f}")


if __name__ == "__main__":
    main()
