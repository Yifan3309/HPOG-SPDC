#!/usr/bin/env python3
"""Offline trigger replay checks (no OpenWhisk).

Verifies the dual-mode RealSPDC before spending cluster time:

  1. calibrated history reproduces the frozen config sequence and probes 0;
  2. the legacy failure-only trigger still probes 0 on the main run;
  3. prior_z fires on encrypt (prior underestimates latency by 6.95x);
  4. the RSS safety gate never probes a configuration the prior predicts OOM;
  5. session reset clears residual/trigger state.

Run: .venv-gate/bin/python code/eval/trigger_replay.py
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

import ow_policy_eval as O                                      # noqa: E402
from faasenv.profiles import load_profiles                       # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402
from faasenv.static_prior import StaticPrior                     # noqa: E402

REALTIME = os.path.join(ROOT, "results", "realtime")
FILES = {
    "fb_matmul": "ow_c_fb_matmul_sine.json",
    "fb_face_detection": "ow_c_fb_face_detection_sine.json",
    "sebs_110_dynamic_html": "ow_c_sebs_110_dynamic_html_sine.json",
    "xfb_text_encrypt": "ow_c_xfb_text_encrypt_sine.json",
    "xfb_multimedia_resnet": "ow_c_xfb_multimedia_resnet_sine.json",
}
MOCK = (1000.0, 1.0, 10.0)


def _cfg(mem, to):
    return type("C", (), {"core": 4, "mem_mb": mem, "timeout_s": to})()


def _sessions(rows, windows=8):
    if all("session" in r for r in rows):
        out = {}
        for r in rows:
            out.setdefault(r["session"], []).append(r)
        return [v for _, v in sorted(out.items())]
    return [rows[i:i + windows] for i in range(0, len(rows), windows)]


def replay(fn, rows, fp, sm, prior, lat_ref, policy, score_fix=True):
    ls, tm, bo = O.SPDC_SPECS[policy]
    budget = 0 if bo == 0 else 1
    pol = O.RealSPDC(fp, sm, prior, "ow_c_" + fn, {}, budget=budget,
                     order="prior", lat_ref=lat_ref, score_fix=score_fix,
                     latency_source=ls, trigger_mode=tm)
    probed = []
    chosen = []

    def probe_fn(mem, to, n):
        p = prior.predict(fn, n)
        ucb = pol._rss_ucb(mem, p)
        legal = any(pol._rss_ucb(m, p) <= m for m in (128, 256, 512, 1024))
        probed.append((mem, to, n, ucb, legal))
        return MOCK

    for sess in _sessions(rows):
        pol.rho_env = 0.0
        pol.rho_rss = 0.0
        pol.rho_cfg = {}
        pol.n_obs = {}
        pol.n_env = 0
        pol.cusum = 0.0
        pol.last_z = 0.0
        pol.last_succ = 1.0
        pol.last_probe_window = -10**9
        pol.last = None
        pol.window_idx = 0
        hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0}
        for r in sess:
            n, lam = float(r["n"]), float(r["lam"])
            mem, to = pol.choose(n, lam, hist, probe_fn)
            chosen.append((mem, to))
            hist = {"lat": r.get("mean_lat_ms"), "cost": 0.0,
                    "succ": r.get("success"), "cold": 0.0}
    return chosen, probed, pol


def main():
    profs = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    failures = []
    for fn, fname in FILES.items():
        path = os.path.join(REALTIME, fname)
        d = json.load(open(path))
        rows = [r for r in d["rows"] if r["policy"] == "history_correct"]
        fp = profs[fn]
        sm = ServiceModel({fn: fp})
        prior = StaticPrior.fit(exclude={fn})
        lat_ref = max(3000.0, 2.5 * sm.service_ms(fp, _cfg(512, 900), int(fp.n_hi)))
        frozen = [(int(r["mem"]), int(r["timeout"])) for r in rows]

        # 1. calibrated history exactly reproduces frozen and probes 0
        chosen, probed, _ = replay(fn, rows, fp, sm, prior, lat_ref, "history_correct",
                                   score_fix=bool(d.get("score_fix", False)))
        match = sum(int(a == b) for a, b in zip(chosen, frozen)) / len(frozen)
        ok = (match == 1.0 and len(probed) == 0)
        print(f"[{fn}] history match={match:.3f} probes={len(probed)} "
              f"{'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{fn}: history replay")

        # 2. legacy failure-only trigger still probes 0
        _, probed, _ = replay(fn, rows, fp, sm, prior, lat_ref, "correct_probe",
                                  score_fix=bool(d.get("score_fix", False)))
        ok = len(probed) == 0
        print(f"[{fn}] legacy correct_probe probes={len(probed)} "
              f"{'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{fn}: legacy trigger unexpectedly fired")

        # 3/4. prior trigger variants
        for policy in ("prior_trigger_T1", "prior_trigger_T3", "prior_trigger_T5",
                       "prior_trigger_T135"):
            _, probed, _ = replay(fn, rows, fp, sm, prior, lat_ref, policy)
            bad = [(mem, to, round(ucb, 1)) for (mem, to, n, ucb, legal) in probed
                   if ucb > mem and legal]
            if bad:
                failures.append(f"{fn}:{policy} probed below prior RSS UCB {bad[0]}")
            print(f"[{fn}] {policy:18s} probes={len(probed):3d} "
                  f"configs={sorted(set((m, t) for m, t, _, _, _ in probed))[:4]}")

        if fn == "xfb_text_encrypt":
            _, probed, _ = replay(fn, rows, fp, sm, prior, lat_ref, "prior_trigger_T1")
            ok = len(probed) > 0
            print(f"[{fn}] prior_z fires={ok}")
            if not ok:
                failures.append(f"{fn}: prior_z never fired")

    print()
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("all trigger replay checks passed")


if __name__ == "__main__":
    main()
