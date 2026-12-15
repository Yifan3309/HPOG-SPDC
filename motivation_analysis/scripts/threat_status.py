#!/usr/bin/env python3
"""Progress of the three threat-closing runs (read-only).

Each run resumes at session granularity: a session counts as done only when its
file holds windows x policies rows. Anything else is re-run from window 0,
because the policy state is sequential and cannot be resumed mid-session.

Usage:
  python3 motivation_analysis/scripts/threat_status.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]

PHASES = {
    "price": {
        "dir": os.path.join(ROOT, "results/ext/realtime/shadow"),
        "pattern": "ow_c_shadow_k1_{fn}_sine.json",
        "policies": ["history_correct", "history_shadow"],
        "sessions": 3,
        "note": "shadow prober, +1 probe/window",
    },
    "residual": {
        "dir": os.path.join(ROOT, "results/ext/realtime_k3"),
        "pattern": "ow_residual_best500k_s1_{fn}_sine.json",
        "policies": ["history_correct", "probe_random_order", "spdc_residual"],
        "sessions": 3,
        "note": "held-out session 2 (sessions 0/1 reused)",
    },
    "bo": {
        "dir": os.path.join(ROOT, "results/ext/realtime/bo_pair"),
        "pattern": "ow_c_bo_pair_{fn}_sine.json",
        "policies": ["bo_online", "bo_online4"],
        "sessions": 3,
        "note": "BO k=1 vs k=4, same session",
    },
}


def phase_progress(name, spec):
    done, detail = 0, {}
    for fn in FUNCS:
        fp = os.path.join(spec["dir"], spec["pattern"].format(fn=fn))
        got = set()
        if os.path.exists(fp):
            try:
                d = json.load(open(fp))
            except Exception:
                d = {}
            windows = int(d.get("windows", 8))
            rows = d.get("rows", [])
            for s in range(spec["sessions"]):
                hay = [r for r in rows if r.get("session") == s]
                if len(hay) >= windows * len(spec["policies"]):
                    got.add(s)
        done += len(got)
        detail[fn] = sorted(got)
    return done, spec["sessions"] * len(FUNCS), detail


def main():
    total_done = total_all = 0
    for name, spec in PHASES.items():
        done, total, detail = phase_progress(name, spec)
        total_done += done
        total_all += total
        print(f"{name:9s} {done:2d}/{total:2d} sessions  ({spec['note']})")
        for fn, ss in detail.items():
            marks = "".join("o" if s in ss else "." for s in range(spec["sessions"]))
            print(f"    {fn:24s} [{marks}]")
    print(f"\ntotal {total_done}/{total_all} sessions")
    if total_done < total_all:
        print("resume with:  motivation_analysis/scripts/run_threat_experiments.sh")


if __name__ == "__main__":
    main()
