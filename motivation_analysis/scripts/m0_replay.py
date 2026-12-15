#!/usr/bin/env python3
"""M0 — replay existing evidence, decompose probe harm, check H1/H2/H3/H5.

Zero new runs. Reads frozen artifacts, writes only under motivation_analysis/.

Key distinction (see PLAN.md):
    reward  = 0.35L + 0.25C + 0.10S + 0.30A - switch - adapt - probe_price
    q0      = reward + probe_price            (price-free quality)
    R_user  = 0.35L + 0.25C + 0.10S + 0.30A   (user traffic only)

The simulator's k=8 reward drop is mostly the 0.01/probe price; q0 keeps rising.
So "dense is harmful" must be shown on A/S, not on that curve.

Outputs:
    results/m0_replay.json
"""
import glob
import json
import os
import statistics as st
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
MA = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(MA, ".."))
sys_path = os.path.join(ROOT, "code")
import sys  # noqa: E402

sys.path.insert(0, sys_path)

from faasenv.profiles import load_profiles  # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402

WINDOW_S = 5.0
W = {"latency": 0.35, "cost": 0.25, "sla": 0.10, "availability": 0.30}
PROBE_PRICE = 0.01

REAL = os.path.join(ROOT, "results", "paper", "real_main_paired.json")
SIM_SUMMARY = os.path.join(ROOT, "results", "sim", "probe_matrix_summary.json")
PROFILES = os.path.join(ROOT, "dataset", "calib", "profiles.json")
REALTIME_GLOB = os.path.join(ROOT, "results", "realtime", "ow_c_*_sine*.json")
OUT = os.path.join(MA, "results", "m0_replay.json")


def _lat_ref(fp: FunctionProfile, sm: ServiceModel) -> float:
    ref = SimpleNamespace(core=4, mem_mb=512, timeout_s=900)
    return max(3000.0, 2.5 * sm.service_ms(fp, ref, fp.n_hi))


def _L(lat_ms: float, success: float, lat_ref: float) -> float:
    if not lat_ms or success <= 0.0:
        return 0.0
    return 1.0 - min(float(lat_ms) / max(lat_ref, 1.0), 1.0)


def _c(v):
    return [round(x, 6) if isinstance(x, float) else x for x in v]


# ---------------------------------------------------------------- real replay
def real_replay():
    d = json.load(open(REAL))
    prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    out = {"meta": d.get("meta", {}), "functions": {}, "summary": {}}
    drops = []

    for fn, fv in d["functions"].items():
        fp = prof[fn]
        sm = ServiceModel({fn: fp})
        lr = _lat_ref(fp, sm)
        h = fv["policies"]["history_correct"]
        Lh = _L(h["lat_ms"], h["success"], lr)
        rec = {"lat_ref_ms": round(lr, 1), "history": h, "policies": {}}

        for pol in ("probe_random_order", "bo_online", "correct_probe", "genie_fixed"):
            if pol not in fv["policies"]:
                continue
            p = fv["policies"][pol]
            Lp = _L(p["lat_ms"], p["success"], lr)
            dR = p["reward"] - h["reward"]
            dA = p["success"] - h["success"]
            dL = Lp - Lh
            contrib_a = W["availability"] * dA
            contrib_l = W["latency"] * dL
            paired = fv.get("paired_vs_history", {}).get(pol, {})
            rec["policies"][pol] = {
                "reward": p["reward"],
                "success": p["success"],
                "lat_ms": p["lat_ms"],
                "probes_per_window": p.get("probes_per_window", 0.0),
                "delta_reward": round(dR, 6),
                "delta_success": round(dA, 6),
                "contrib_availability": round(contrib_a, 6),
                "contrib_latency": round(contrib_l, 6),
                "residual_cost_sla": round(dR - contrib_a - contrib_l, 6),
                "ci95_window": paired.get("ci95_window"),
                "ci95_session_cluster": paired.get("ci95_session_cluster"),
            }
            if pol == "probe_random_order":
                drops.append({
                    "function": fn,
                    "delta": dR,
                    "succ": p["success"],
                    "contrib_a": contrib_a,
                    "contrib_l": contrib_l,
                })
        out["functions"][fn] = rec

    neg = [x for x in drops if x["delta"] < 0]
    tot_drop = sum(-x["delta"] for x in neg)
    # Explained = A/L harm, capped at the observed drop per function, so a
    # cost saving cannot make the explained share exceed 100%.
    expl = sum(min(-x["delta"], max(0.0, -(x["contrib_a"] + x["contrib_l"]))) for x in neg)
    out["summary"] = {
        "n_functions": len(drops),
        "n_random_probe_negative": len(neg),
        "n_random_probe_positive": len(drops) - len(neg),
        "mean_delta_random_probe": round(st.mean(x["delta"] for x in drops), 6),
        "total_negative_drop": round(tot_drop, 6),
        "availability_latency_explained": round(expl, 6),
        "explained_fraction": round(expl / tot_drop, 4) if tot_drop > 0 else None,
        "per_function": [
            {
                "function": x["function"],
                "delta_reward": round(x["delta"], 6),
                "success": x["succ"],
                "contrib_availability": round(x["contrib_a"], 6),
                "contrib_latency": round(x["contrib_l"], 6),
                "explained_by_A_L": round(min(-x["delta"], max(0.0, -(x["contrib_a"] + x["contrib_l"]))), 6),
            }
            for x in drops
        ],
        "failures": [
            {"function": x["function"], "success": x["succ"], "delta": round(x["delta"], 6)}
            for x in drops if x["succ"] < 0.999
        ],
    }
    return out


# ----------------------------------------------------------------- sim replay
def sim_replay():
    d = json.load(open(SIM_SUMMARY))
    by = d["by_policy"]
    out = {"meta": d.get("meta", {}), "scenarios": {}}
    for scen in ("std", "bias", "r4"):
        rows = {k.split("/", 1)[1]: v for k, v in by.items() if k.startswith(scen + "/")}
        fams = {}
        for fam in ("rule_probe", "prior_order", "bo_online", "random_order", "n_order"):
            keys = [k for k in rows if k.startswith(fam + "_b")]
            if not keys:
                continue
            ks = sorted({int(k.rsplit("_b", 1)[1]) for k in keys})
            pts = []
            for k in ks:
                v = rows[f"{fam}_b{k}"]
                pts.append({
                    "k": k,
                    "reward": v["reward_per_step"],
                    "q0": v["q0"],
                    "probes_per_window": v["probes_per_window"],
                })
            k_star_reward = max(pts, key=lambda x: x["reward"])["k"]
            k_star_q0 = max(pts, key=lambda x: x["q0"])["k"]
            fams[fam] = {
                "points": pts,
                "k_star_reward": k_star_reward,
                "k_star_q0": k_star_q0,
                "q0_gain_b4_to_b8": next(
                    (p["q0"] for p in pts if p["k"] == 8), None
                ),
            }
        hist = rows.get("history")
        trig = rows.get("trigger")
        oracle = rows.get("oracle")
        out["scenarios"][scen] = {
            "history": {"reward": hist["reward_per_step"], "q0": hist["q0"]} if hist else None,
            "trigger": {
                "reward": trig["reward_per_step"],
                "q0": trig["q0"],
                "probes_per_window": trig["probes_per_window"],
                "break_even_price": trig["break_even_price"],
            } if trig else None,
            "oracle": {
                "reward": oracle["reward_per_step"],
                "q0": oracle["q0"],
                "probes_per_window": oracle["probes_per_window"],
            } if oracle else None,
            "families": fams,
        }
    return out


# --------------------------------------------------------------- price replay
def price_replay():
    obs = []
    for f in sorted(glob.glob(REALTIME_GLOB)):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        groups = {}
        for r in d.get("rows", []):
            key = (r.get("policy"), r.get("session"))
            g = groups.setdefault(key, {"wall": 0.0, "probes": 0})
            g["wall"] = max(g["wall"], float(r.get("probe_wall_s") or 0.0))
            g["probes"] = max(g["probes"], int(r.get("probe_invocations") or 0))
        for (pol, sess), g in groups.items():
            if g["probes"] <= 0 or g["wall"] <= 0:
                continue
            per = g["wall"] / g["probes"]
            obs.append({
                "file": os.path.basename(f),
                "function": d.get("function"),
                "policy": pol,
                "session": sess,
                "probes": g["probes"],
                "wall_s_total": round(g["wall"], 3),
                "wall_s_per_probe": round(per, 3),
                "lambda_time_upper": round(per / WINDOW_S, 3),
            })
    vals = [o["wall_s_per_probe"] for o in obs]
    return {
        "observations": obs,
        "summary": {
            "n": len(obs),
            "p50_wall_s": round(st.median(vals), 3) if vals else None,
            "min_wall_s": round(min(vals), 3) if vals else None,
            "max_wall_s": round(max(vals), 3) if vals else None,
            "lambda_time_p50": round(st.median(vals) / WINDOW_S, 3) if vals else None,
            "note": "wall includes the wsk CLI subprocess; upper bound, not reward units",
        },
    }


def main():
    out = {
        "meta": {
            "generated_by": "motivation_analysis/scripts/m0_replay.py",
            "window_s": WINDOW_S,
            "weights": W,
            "probe_price_sim": PROBE_PRICE,
            "inputs": [os.path.relpath(x, ROOT) for x in (REAL, SIM_SUMMARY, PROFILES)],
            "notes": [
                "dA and dL are exact given stored mean latency; dS is a mean-latency proxy.",
                "residual_cost_sla includes C, S, and the p95-vs-mean approximation.",
                "sim q0 is price-free quality; do not read the k=8 reward drop as harm.",
            ],
        },
        "real": real_replay(),
        "sim": sim_replay(),
        "price": price_replay(),
    }

    rs = out["real"]["summary"]
    # H1: does naive/dense probing lose, and with what CI?
    h1 = rs["n_random_probe_negative"] >= 4 and rs["mean_delta_random_probe"] < 0
    # H2: is >=50% of the negative drop explained by A (+L)?
    h2 = rs["explained_fraction"] is not None and rs["explained_fraction"] >= 0.5
    # H3: on the real grid available (k=0 vs k=1), does the gain collapse to zero
    # for most functions while one function still benefits?
    sim = out["sim"]["scenarios"]
    kstars = {s: sim[s]["families"].get("rule_probe", {}).get("k_star_q0")
              for s in sim}
    h3 = rs["n_random_probe_negative"] >= 3 and rs["n_random_probe_positive"] >= 1
    # price range vs sim break-evens
    be = [sim[s]["trigger"]["break_even_price"] for s in sim if sim[s].get("trigger")]
    out["verdicts"] = {
        "H1_dense_is_dominated": h1,
        "H2_harm_is_availability_latency": h2,
        "H3_kstar_collapses": h3,
        "H5_price_range": {
            "sim_break_even_min": min(be) if be else None,
            "sim_break_even_max": max(be) if be else None,
            "measured_wall_s_p50": out["price"]["summary"]["p50_wall_s"],
            "measured_lambda_time_p50": out["price"]["summary"]["lambda_time_p50"],
            "comparable_units": False,
        },
        "k_star_q0_sim_at_zero_price": kstars,
        "sim_q0_monotone_to_k8": all(v == 8 for v in kstars.values() if v is not None),
        "H3_scope": "real grid is {0,1}; M1 extends to {0,1,2,4}",
        "note_sim": "q0 increases to k=8 in all scenarios, so the simulator does NOT "
                    "show dense probing is harmful at zero price; the k=8 reward drop "
                    "is the 0.01/probe penalty.",
    }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)

    # human-readable summary
    print("== M0 replay ==")
    print(f"real: {rs['n_functions']} functions, random-probe negative on "
          f"{rs['n_random_probe_negative']}, mean ΔR={rs['mean_delta_random_probe']}")
    if rs["explained_fraction"] is not None:
        print(f"      A+L explain {rs['explained_fraction']*100:.1f}% of the negative drop")
    for f in rs["failures"]:
        print(f"      failure: {f['function']} succ={f['success']:.3f} ΔR={f['delta']:+.4f}")
    print("sim k* (q0):", kstars)
    print("price: per-probe wall p50 =", out["price"]["summary"]["p50_wall_s"], "s")
    print("verdicts:", {k: v for k, v in out["verdicts"].items() if k != "H5_price_range"})
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
