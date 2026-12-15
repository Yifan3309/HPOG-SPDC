#!/usr/bin/env python3
"""Replay decision policies on measured cells (no platform).

Idea: every (function, session, window, mem, timeout) we have ever measured is a
cell with a measured reward and latency.  We can therefore run a policy offline
by letting it *choose* a configuration and then looking up what that
configuration actually did in that window.

It runs three conditions per function and compares them on the same windows:
    history / unbiased model   -- fidelity check (should match the real run)
    history / shape-wrong prior -- decision model that believes memory buys no
                                   CPU (c_eff=1); a scalar latency bias is *not*
                                   used because rho_env absorbs it in one window
    probe2  / shape-wrong prior -- ambiguity-triggered probing that accepts only
                                   on measured-vs-measured evidence

Reported: delta reward vs the real campaign, probes per session, switches, and
how much of the shape-induced damage probing recovers.

Caveat: the replay hands the probe policy the incumbent's latency from pooled
cells (same function/config, same n bucket). A real run has to measure it, so
the recovery here is an optimistic bound.

Usage
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/replay_probe.py
    PYTHONPATH=code ./.venv-gate/bin/python code/eval/replay_probe.py --margin 0.2 --sessions 3
"""
import argparse
import collections
import copy
import json
import math
import os
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, os.path.join(ROOT, "code", "eval"))
sys.path.insert(0, os.path.join(ROOT, "code", "realtime"))

from build_cell_table import DEFAULT_INPUTS, load_rows          # noqa: E402
from faasenv.profiles import load_profiles                      # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402
from faasenv.static_prior import StaticPrior                    # noqa: E402
from ow_policy_eval import RealSPDC, REAL_ACTIONS, FUNCS as SPECS  # noqa: E402


class Probe2(RealSPDC):
    """Probe only when the model is ambiguous or recently wrong, and accept only
    on measured-vs-measured evidence.

    Differences from RealSPDC: (i) trigger is score margin / recent prediction
    error instead of failure; (ii) the candidate is the best *memory-distinct*
    alternative, never the incumbent; (iii) the acceptance test compares the
    probed latency with the last *measured* latency of the incumbent, not with
    the model prediction.
    """

    def __init__(self, *args, kappa=1.25, margin=0.05, **kw):
        super().__init__(*args, **kw)
        self.kappa = float(kappa)
        self.margin = float(margin)
        self.lat_seen = {}
        self.lat_prior = None
        self.n_probes = 0
        self.n_switch = 0
        self.n_fire_uncovered = 0

    def choose(self, n, lam, hist, probe_fn=None, mem_cap=None):
        hist = hist or {}
        succ = hist.get("succ")
        self._nb = round(math.log(max(n, 1)))
        self._absorb(hist.get("lat") if hist else None, succ)
        if self.last is not None and hist.get("lat"):
            self.lat_seen[(self.last[0], self._nb)] = float(hist["lat"])
        p = self.prior.predict(self.fp.name, n)
        acts = [a for a in REAL_ACTIONS if mem_cap is None or a[0] <= mem_cap]
        sc = {a: self._score(*a, n, lam, p) for a in acts}
        a0 = max(acts, key=lambda a: sc[a])
        nb = round(math.log(max(n, 1)))          # cache key: latency depends on n
        alts = [a for a in acts if a[0] != a0[0]]
        # if the model is flat along memory it cannot rank the mem axis, so the
        # only informative probe is the strongest memory at the same timeout
        mems = sorted({m for m, _ in acts})
        flat = True
        if len(mems) > 1:
            lat_lo = min(pred for pred in (self._base_lat(m, a0[1], n, lam, p) for m in mems))
            lat_hi = max(pred for pred in (self._base_lat(m, a0[1], n, lam, p) for m in mems))
            flat = lat_hi <= 1.10 * max(lat_lo, 1e-6)
        if flat:
            ups = [a for a in acts if a[1] == a0[1] and a[0] > a0[0]]
            cand = max(ups, key=lambda a: a[0]) if ups else (max(alts, key=lambda a: sc[a]) if alts else None)
        else:
            cand = max(alts, key=lambda a: sc[a]) if alts else None
        prev_err = 0.0
        lb = getattr(self, "last_base", None)
        if self.last is not None and lb and lb > 1e-6 and hist.get("lat"):
            prev_err = abs(math.log(max(hist["lat"], 1e-3) / max(lb, 1e-3)))
        fire = cand is not None and ((sc[a0] - sc[cand]) < self.margin
                                     or prev_err > math.log(1.3))
        chosen = a0
        fire = fire or flat
        if fire and probe_fn is not None:
            key = (cand, nb)
            if key in self.lat_seen:
                lat_c, succ_c = self.lat_seen[key], 1.0
            else:
                lat_c, succ_c, _ = probe_fn(cand[0], cand[1], n)
                if lat_c is not None:
                    self.n_probes += 1
                    self.lat_seen[key] = float(lat_c)
            if lat_c is None:
                self.n_fire_uncovered += 1
            else:
                lat_inc = self.lat_seen.get((a0, nb))
                if lat_inc is None and self.lat_prior is not None:
                    lat_inc = self.lat_prior(a0, nb)
                ok = succ_c is None or succ_c >= 0.5
                if ok and lat_inc is not None and float(lat_c) < self.kappa * float(lat_inc):
                    chosen = cand
                    self.n_switch += 1
        self.last = (chosen, n, lam, self._base_lat(*chosen, n, lam, p))
        return chosen

FN5 = ["xfb_text_encrypt", "fb_matmul", "xfb_multimedia_resnet",
       "fb_face_detection", "sebs_110_dynamic_html"]
MAIN_TAG = "m3"


class FlatMemModel(ServiceModel):
    """Decision model that believes memory does not buy CPU (c_eff = 1).

    A scalar latency bias is absorbed by rho_env after one window; a *shape*
    error like this one is not, because it flattens the ranking across memory.
    Only probing (or choosing) another memory can reveal the truth.
    """

    def effective_cores(self, core, mem_mb):
        return min(float(core), 1.0)


def bias_profile(fp, k):
    """Return a copy of the profile with every latency multiplied by k."""
    g = copy.deepcopy(fp)
    for op in g.ops:
        op.t1_ms *= k
        if op.t2_ms:
            op.t2_ms *= k
        op.t4_ms *= k
    return g


def build_cells(patterns):
    rows, files = load_rows(patterns)
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(r["_fn"], r["_session"], r["t"], r["mem"], r["timeout"])].append(r)
    out = {}
    for key, obs in cells.items():
        rew = [o["reward"] for o in obs if o.get("reward") is not None]
        lat = [o["mean_lat_ms"] for o in obs if o.get("mean_lat_ms") is not None]
        succ = [o["success"] for o in obs if o.get("success") is not None]
        ns = [o.get("n") for o in obs if o.get("n") is not None]
        out[key] = {
            "n": st.median(ns) if ns else None,
            "reward": st.median(rew) if rew else None,
            "lat": st.median(lat) if lat else None,
            "succ": st.median(succ) if succ else None,
            "n_obs": len(obs),
            "spread": (max(rew) - min(rew)) if len(rew) > 1 else 0.0,
        }
    return out, files, len(rows)


def build_pooled(cells):
    """(fn, mem, timeout, n-bucket) -> observations over all sessions."""
    acc = collections.defaultdict(list)
    for (fn, s, t, mem, to), c in cells.items():
        if c["lat"] is None:
            continue
        nb = round(math.log(max(c.get("n") or 1.0, 1.0)))
        acc[(fn, mem, to, nb)].append(c)
    return acc


def pooled_lat(pooled, fn, cfg, nb):
    pl = pooled.get((fn, cfg[0], cfg[1], nb))
    return st.median([x["lat"] for x in pl]) if pl else None


def load_reference(fn, tag=MAIN_TAG):
    """Per-window ground truth: {(policy, session, t) -> row}."""
    path = os.path.join(ROOT, "results", "realtime", f"ow_c_{tag}_{fn}_sine.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    ref = {}
    for r in d["rows"]:
        if r.get("session") is None:
            continue
        ref[(r["policy"], r["session"], r["t"])] = r
    return d, ref


def window_table(d, ref):
    """(session, t) -> workload, using history rows as the workload source."""
    wl = {}
    for (s, t), r in ref.items():
        if r["policy"] != "history_correct":
            continue
        wl[(s, t)] = {"n": float(r["n"]), "lam": float(r["lam"])}
    return wl


def run_session(fn, s, wl, rows, cells, pooled, fp, sm, prior, lat_ref, policy,
                kappa=1.25, margin=0.05):
    """Run one policy over one session's windows; return {(s,t): reward}."""
    kw = dict(budget=1 if policy == "probe2" else 0, probe_reps=1,
              order="prior", lat_ref=lat_ref, force_probe_every=0,
              shadow=False, score_fix=True)
    if policy == "probe2":
        spdc = Probe2(fp, sm, prior, "replay", {}, kappa=kappa, margin=margin, **kw)
        spdc.lat_prior = lambda cfg, nb, _fn=fn, _p=pooled: pooled_lat(_p, _fn, cfg, nb)
    else:
        spdc = RealSPDC(fp, sm, prior, "replay", {}, **kw)
    hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0}
    out = {}
    imputed = 0
    for t in sorted(wl):
        n, lam = wl[t]["n"], wl[t]["lam"]
        probe_fn = None
        if policy == "probe2":
            def probe_fn(mem, to, nn, _fn=fn, _s=s, _t=t):
                c = cells.get((_fn, _s, _t, mem, to))
                if c is None or c["lat"] is None:
                    pl = pooled.get((_fn, mem, to, round(math.log(max(nn, 1)))))
                    if not pl:
                        return None, None, 0.0
                    c = {"lat": st.median([x["lat"] for x in pl]),
                         "succ": st.median([x["succ"] for x in pl])}
                    nonlocal_imp[0] += 1
                return c["lat"], c["succ"], 0.0
        nonlocal_imp = [0]
        mem, to = spdc.choose(n, lam, hist, probe_fn=probe_fn)
        cell = cells.get((fn, s, t, mem, to))
        reward = cell["reward"] if cell and cell["lat"] is not None else None
        out[(s, t)] = reward
        nb = round(math.log(max(n, 1)))
        if cell is None or cell["lat"] is None:
            pl = pooled.get((fn, mem, to, nb))
            if pl:
                out[(s, t)] = st.median([x["reward"] for x in pl if x.get("reward") is not None])
        lat_obs = cell["lat"] if cell else (st.median([x["lat"] for x in pooled[(fn, mem, to, nb)]])
                                            if pooled.get((fn, mem, to, nb)) else None)
        succ = cell["succ"] if cell else 1.0
        hist = {"lat": float(lat_obs) if lat_obs else 0.0, "cost": 0.0,
                "succ": float(succ) if succ is not None else 1.0, "cold": 0.0}
        if lat_obs is None:
            spdc.last = None
    return out, {"probes": getattr(spdc, "n_probes", 0),
                 "imputed": imputed,
                 "switches": getattr(spdc, "n_switch", 0),
                 "uncov": getattr(spdc, "n_fire_uncovered", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", nargs="*", default=FN5)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--kappa", type=float, default=1.25)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "paper", "replay_probe.json"))
    a = ap.parse_args()

    cells, files, nrows = build_cells(DEFAULT_INPUTS)
    pooled = build_pooled(cells)
    print(f"cells: {len(cells)} unique from {nrows} measurements / {len(files)} files")
    profs = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    conds = [("history", "unbiased"), ("history", "shape"), ("probe2", "shape")]
    results = {}
    for fn in a.functions:
        got = load_reference(fn)
        if not got:
            continue
        _, ref = got
        hist_rows = {s: {t: r for (p, ss, t), r in ref.items()
                         if p == "history_correct" and ss == s}
                     for s in range(a.sessions)}
        fp0 = profs[fn]
        sm0 = ServiceModel({fn: fp0})
        spec = SPECS.get(fn) or {}
        n_hi = int(spec.get("n_hi", fp0.n_hi))
        rc = type("C", (), {"core": 4, "mem_mb": 512, "timeout_s": 900})()
        lat_ref = max(3000.0, 2.5 * sm0.service_ms(fp0, rc, n_hi))
        prior = StaticPrior.fit(exclude={fn})
        per = {}
        for policy, bias in conds:
            fp = fp0 if bias == "unbiased" else bias_profile(fp0, 1.0)
            sm = ServiceModel({fn: fp}) if bias == "unbiased" else FlatMemModel({fn: fp})
            rw, st_ = {}, collections.Counter()
            for s in range(a.sessions):
                if not hist_rows[s]:
                    continue
                wl = {t: {"n": float(r["n"]), "lam": float(r["lam"])}
                      for t, r in hist_rows[s].items()}
                o, extra = run_session(fn, s, wl, hist_rows[s], cells, pooled, fp, sm,
                                       prior, lat_ref, policy, a.kappa, a.margin)
                rw.update(o)
                st_.update(extra)
            per[(policy, bias)] = (rw, st_)
        ref_rw = {k: hist_rows[k[0]][k[1]]["reward"] for k in per[("history", "unbiased")][0]}
        base = per[("history", "unbiased")][0]
        rows = []
        print(f"\n=== {fn} ===  lat_ref={lat_ref:.0f}ms")
        for key, (rw, st_) in per.items():
            common = [k for k in rw if rw[k] is not None and ref_rw.get(k) is not None]
            same_as_base = [k for k in rw if base.get(k) is not None and rw[k] is not None]
            d_vs_real = (st.mean(rw[k] - ref_rw[k] for k in common) if common else None)
            agree = sum(1 for k in same_as_base if abs(rw[k] - base[k]) < 1e-9)
            rows.append(((key[0], key[1]), len(common), d_vs_real, agree,
                         st_["probes"], st_["imputed"], st_["switches"]))
            print(f"  {key[0]:8} {key[1]:9} covered {len(common):2}  "
                  f"delta vs real history {(d_vs_real if d_vs_real is not None else float('nan')):+.3f}  "
                  f"probes {st_['probes']:2} (imputed {st_['imputed']:2})  "
                  f"switches {st_['switches']:2}")
        # probe2 gain on the windows where both history-shape and probe2-shape exist
        hs = per[("history", "shape")][0]
        p2 = per[("probe2", "shape")][0]
        both = [k for k in p2 if p2.get(k) is not None and hs.get(k) is not None]
        if both:
            gain = st.mean(p2[k] - hs[k] for k in both)
            print(f"  -> probe2 recovers {gain:+.3f} over shape-biased history "
                  f"on {len(both)} common windows")
            results.setdefault(fn, {})["probe2_gain_vs_shape"] = gain
        results.setdefault(fn, {})["conditions"] = [
            {"policy": r[0][0], "bias": r[0][1], "covered": r[1],
             "delta_vs_real": r[2], "agree_with_unbiased": r[3],
             "probes": r[4], "imputed": r[5], "switches": r[6]} for r in rows]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"cells": len(cells), "kappa": a.kappa, "margin": a.margin,
               "results": results}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("\n写盘:", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
