#!/usr/bin/env python3
"""Offline attribution: how much of SPDC-History comes from calibration truth,
the RF prior, and the history residual?

Reads the frozen real rows (the same files behind Table VI) and replays the
decision at each window with ``RealSPDC`` under four variants:

  calibrated      : sm.service_ms(fp) + sm.rss_mb(fp) + history residuals
                    (this is the current real controller; should reproduce the
                    frozen history_correct configs)
  calibrated-nores: same scoring, residual correction disabled
  prior           : HPOG RF prior (t1/multi/rss) + history residuals
  prior-nores     : prior scoring, residual correction disabled

For each variant we report configuration agreement with the frozen
history_correct rows, the mean predicted score of the chosen configuration,
and the switch rate against the current controller.  Counterfactual configs
have no measured reward, so the mean *predicted* score is reported only as a
diagnostic; the measured history reward is shown for reference.

We also replay ``prior_only`` (the RF profile's own config heuristic) and
report how often its choice differs from the calibrated controller, which is
the direct source of the "history vs prior-only" gap in Table VI.

Run: .venv-gate/bin/python code/eval/attr_calibration.py
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "code", "realtime"))

import ow_policy_eval as O                                  # noqa: E402
from faasenv.profiles import load_profiles                   # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402
from faasenv.static_prior import StaticPrior                 # noqa: E402

REALTIME = os.path.join(ROOT, "results", "realtime")
OUT = os.path.join(ROOT, "results", "eval", "calibration_attribution.json")

FILES = {
    "fb_matmul": "ow_c_fb_matmul_sine.json",
    "fb_face_detection": "ow_c_fb_face_detection_sine.json",
    "sebs_110_dynamic_html": "ow_c_sebs_110_dynamic_html_sine.json",
    "xfb_text_encrypt": "ow_c_xfb_text_encrypt_sine.json",
    "xfb_multimedia_resnet": "ow_c_xfb_multimedia_resnet_sine.json",
}


def _cfg(mem, to):
    return type("C", (), {"core": 4, "mem_mb": mem, "timeout_s": to})()


def prior_base_ms(p, mem, n):
    """Prior-predicted service time for a real (mem, timeout) action.

    Mirrors the simulator's SPDC prior path: t1 scaled by the prior's
    multi-core speedup on the effective-core share, with the sub-core
    throttling factor of the service model.
    """
    ce = O.eff_cores(mem)
    core_eff = min(ce, 4.0)
    spd = 1.0 + max(0.0, p.multi - 1.0) * (core_eff - 1.0) / 3.0
    svc = p.t1_ms / max(spd, 1e-3)
    if ce < 1.0:
        svc /= ce
    return svc


class ReplaySPDC(O.RealSPDC):
    """RealSPDC with a switchable latency source and optional residuals."""

    def __init__(self, *a, mode="calibrated", use_residual=True, **kw):
        super().__init__(*a, budget=0, **kw)
        self.mode = mode
        self.use_residual = bool(use_residual)

    def _base_lat(self, mem, to, n, lam, p):
        if self.mode == "prior":
            return prior_base_ms(p, mem, n)
        return super()._base_lat(mem, to, n, lam, p)

    def _score(self, mem, to, n, lam, p):
        if not self.use_residual:
            # same score, but no rho_env/rho_cfg correction
            lat = self._base_lat(mem, to, n, lam, p)
            rss = p.rss_mb * math.exp(2.0 * p.std.get("log_rss", 0.5))
            if rss > mem and rss > 0:
                return -1e3 - (rss - mem) / max(mem, 1)
            lat_ucb = lat * math.exp(1.5 * p.std.get("log_t1", 0.5))
            ok = lat_ucb <= to * 1000.0
            billed = min(lat, to * 1000.0)
            cost = self.sm.cost_usd(_cfg(mem, to), billed)
            scale = self.lat_ref if self.score_fix else 3000.0
            sla_hit = (lat < self.lat_ref) if self.score_fix else (lat < 500)
            return (O.REWARD_WEIGHTS["latency"] * (1 - min(billed / scale, 1))
                    + O.REWARD_WEIGHTS["cost"] * (1 - min(cost / 1e-4, 1))
                    + O.REWARD_WEIGHTS["sla"] * (1.0 if (sla_hit and ok) else 0.0)
                    + O.REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))
        return super()._score(mem, to, n, lam, p)

    def _absorb(self, obs_lat, succ):
        if self.use_residual:
            super()._absorb(obs_lat, succ)

    def reset_state(self):
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.last = None


def _hist_from_row(r):
    return {"lat": r.get("mean_lat_ms"), "cost": 0.0,
            "succ": r.get("success"), "cold": 0.0}


def _sessions(rows, windows):
    if all("session" in r for r in rows):
        out = {}
        for r in rows:
            out.setdefault(r["session"], []).append(r)
        return [v for _, v in sorted(out.items())]
    return [rows[i:i + windows] for i in range(0, len(rows), windows)]


def replay(rows, fn, fp, sm, prior, lat_ref, score_fix, mode, use_residual):
    pol = ReplaySPDC(fp, sm, prior, "ow_c_" + fn, {}, lat_ref=lat_ref,
                     score_fix=score_fix, mode=mode, use_residual=use_residual)
    chosen, pred_chosen, pred_exec = [], [], []
    for sess in _sessions(rows, 8):
        pol.reset_state()
        hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0}
        for r in sess:
            n, lam = float(r["n"]), float(r["lam"])
            mem, to = pol.choose(n, lam, hist, None)
            p = prior.predict(fn, n)
            chosen.append((mem, to))
            scores = [pol._score(m, t, n, lam, p) for (m, t) in O.REAL_ACTIONS]
            pred_chosen.append(scores[O.REAL_ACTIONS.index((mem, to))])
            pred_exec.append(scores[O.REAL_ACTIONS.index((int(r["mem"]), int(r["timeout"])))])
            hist = _hist_from_row(r)
    return chosen, np.array(pred_chosen), np.array(pred_exec)


def summarize(rows, chosen, pred_chosen, pred_exec, ref_chosen):
    n = len(rows)
    match = sum(int(c == (int(r["mem"]), int(r["timeout"])))
                for c, r in zip(chosen, rows)) / max(n, 1)
    switch = sum(int(c != rc) for c, rc in zip(chosen, ref_chosen)) / max(n, 1)
    feas = pred_chosen > -1e2
    return {
        "config_match_rate": round(match, 4),
        "switch_vs_calibrated_rate": round(switch, 4),
        "mean_pred_chosen": round(float(np.mean(pred_chosen[feas])), 4) if feas.any() else None,
        "feasible_rate": round(float(feas.mean()), 4),
        "mean_pred_exec": round(float(np.mean(pred_exec[feas])), 4) if feas.any() else None,
    }


CAMPAIGNS = {
    "fb_matmul": ("ow_c_fb_matmul_sine.json",
                  "ow_c_m3_fb_matmul_sine.json",
                  "ow_c_m3r_fb_matmul_sine.json"),
    "fb_face_detection": ("ow_c_fb_face_detection_sine.json",
                          "ow_c_m3_fb_face_detection_sine.json",
                          "ow_c_m3r_fb_face_detection_sine.json"),
    "sebs_110_dynamic_html": ("ow_c_sebs_110_dynamic_html_sine.json",
                              "ow_c_m3_sebs_110_dynamic_html_sine.json",
                              "ow_c_m3r_sebs_110_dynamic_html_sine.json"),
    "xfb_text_encrypt": ("ow_c_xfb_text_encrypt_sine.json",
                         "ow_c_m3_xfb_text_encrypt_sine.json",
                         "ow_c_m3r_xfb_text_encrypt_sine.json"),
    "xfb_multimedia_resnet": ("ow_c_xfb_multimedia_resnet_sine.json",
                              "ow_c_m3_xfb_multimedia_resnet_sine.json",
                              "ow_c_m3r_xfb_multimedia_resnet_sine.json"),
}


def campaign_comparison():
    """Legacy (paper table) vs corrected score_fix campaigns."""
    out = {}
    for fn, (legacy, m3, m3r) in CAMPAIGNS.items():
        def load(name):
            path = os.path.join(REALTIME, name)
            if not os.path.exists(path):
                return None
            d = json.load(open(path))
            by = {}
            for r in d["rows"]:
                by.setdefault(r["policy"], []).append(r)
            return d, by

        row = {}
        for tag, name in (("legacy", legacy), ("m3", m3), ("m3r", m3r)):
            got = load(name)
            if got is None:
                continue
            d, by = got
            means = {p: round(float(np.mean([r["reward"] for r in rs])), 4)
                     for p, rs in by.items() if "reward" in rs[0]}
            row[tag] = {"score_fix": bool(d.get("score_fix", False)),
                        "n_rows_per_policy": len(next(iter(by.values()))),
                        "means": means}
        # paired deltas in m3r (same 2 sessions)
        got = load(m3r)
        if got is not None:
            d, by = got
            h = {(r["session"], r["t"]): r for r in by.get("history_correct", [])}
            deltas = {}
            for p, rs in by.items():
                if p == "history_correct":
                    continue
                vals = [r["reward"] - h[(r["session"], r["t"])]["reward"]
                        for r in rs if (r["session"], r["t"]) in h]
                if vals:
                    deltas[p] = round(float(np.mean(vals)), 4)
            row["m3r_paired_delta_vs_history"] = deltas
        out[fn] = row
    return out


def main():
    profs = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    result = {}
    for fn, fname in FILES.items():
        path = os.path.join(REALTIME, fname)
        if not os.path.exists(path):
            print(f"[skip] missing {path}")
            continue
        d = json.load(open(path))
        score_fix = bool(d.get("score_fix", False))
        windows = int(d.get("windows", 8))
        rows = [r for r in d["rows"] if r.get("policy") == "history_correct"]
        prior_rows = [r for r in d["rows"] if r.get("policy") == "prior_only"]
        if not rows:
            print(f"[skip] {fn}: no history_correct rows")
            continue
        fp = profs[fn]
        sm = ServiceModel({fn: fp})
        prior = StaticPrior.fit(exclude={fn})
        lat_ref = max(3000.0, 2.5 * sm.service_ms(fp, _cfg(512, 900), int(fp.n_hi)))

        variants = {}
        ref_chosen = None
        for mode, res in (("calibrated", True), ("calibrated", False),
                          ("prior", True), ("prior", False)):
            key = mode + ("+res" if res else "-nores")
            chosen, pc, pe = replay(rows, fn, fp, sm, prior, lat_ref,
                                    score_fix, mode, res)
            if ref_chosen is None:
                ref_chosen = chosen
            variants[key] = summarize(rows, chosen, pc, pe, ref_chosen)

        # prior_only heuristic: agreement with the calibrated controller
        prior_chosen = []
        for r in rows:
            p = prior.predict(fn, float(r["n"]))
            core, mem, to = p.config()
            prior_chosen.append((O._bucket_mem(mem), O._bucket_to(to)))
        variants["prior_only"] = {
            "config_match_rate": round(sum(
                int(c == (int(r["mem"]), int(r["timeout"])))
                for c, r in zip(prior_chosen, rows)) / max(len(rows), 1), 4),
            "switch_vs_calibrated_rate": round(sum(
                int(c != rc) for c, rc in zip(prior_chosen, ref_chosen)) / max(len(rows), 1), 4),
        }
        variants["_meta"] = {
            "score_fix": score_fix,
            "windows": windows,
            "n_windows": len(rows),
            "measured_history_reward": round(
                float(np.mean([r["reward"] for r in rows])), 4),
            "measured_prior_only_reward": round(
                float(np.mean([r["reward"] for r in prior_rows])), 4)
            if prior_rows else None,
        }
        result[fn] = variants
        print(f"\n== {fn} (score_fix={score_fix}, n={len(rows)}, "
              f"history={variants['_meta']['measured_history_reward']:.4f}, "
              f"prior_only={variants['_meta']['measured_prior_only_reward']}) ==")
        for k in ("calibrated+res", "calibrated-nores", "prior+res",
                  "prior-nores", "prior_only"):
            v = variants[k]
            print(f"  {k:16s} match={v['config_match_rate']:.3f} "
                  f"switch={v['switch_vs_calibrated_rate']:.3f} "
                  + (f"pred={v['mean_pred_chosen']:+.4f} feas={v['feasible_rate']:.2f}"
                     if v.get("mean_pred_chosen") is not None else ""))

    result["_campaign_comparison"] = campaign_comparison()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(result, open(OUT, "w"), indent=1, ensure_ascii=False)
    print("\n== campaign comparison (legacy vs score_fix) ==")
    for fn, c in result["_campaign_comparison"].items():
        print(f"  {fn}: "
              f"legacy hist={c.get('legacy', {}).get('means', {}).get('history_correct')} "
              f"m3 hist={c.get('m3', {}).get('means', {}).get('history_correct')} "
              f"m3r delta={c.get('m3r_paired_delta_vs_history')}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
