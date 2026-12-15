#!/usr/bin/env python3
"""Live status of a real-machine campaign (function x session x policy).

Shows completion grid, per-policy partial aggregates, probe counts parsed from
the run log, the eval process state and an ETA.

Usage
    ./.venv-gate/bin/python motivation_analysis/scripts/campaign_status.py m3r
    ./.venv-gate/bin/python motivation_analysis/scripts/campaign_status.py m3 --log ...
    ./.venv-gate/bin/python motivation_analysis/scripts/campaign_status.py m3r --watch 10

Exit code: 0 when all units are complete, 2 when work remains, 1 on error.
"""
import argparse
import glob
import json
import os
import re
import statistics as st
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FUNCS = ["xfb_text_encrypt", "fb_matmul", "xfb_multimedia_resnet",
         "fb_face_detection", "sebs_110_dynamic_html"]
PROBE_RE = re.compile(r"\[(\w+)\s*\] t=.*?\bprobes=(\d+)")


def fmt_dur(sec):
    if sec is None or sec != sec or sec <= 0:
        return "?"
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def avg(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def proc_start_epoch(pid):
    try:
        parts = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        ticks = int(parts[19])
        hz = os.sysconf("SC_CLK_TCK")
        uptime = float(open("/proc/uptime").read().split()[0])
        return time.time() - (uptime - ticks / hz)
    except Exception:
        return None


def find_pids(tag):
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            cl = open(os.path.join(d, "cmdline"), "rb").read().replace(b"\0", b" ").decode()
        except Exception:
            continue
        toks = cl.split()
        if not any(t.endswith("ow_policy_eval.py") for t in toks):
            continue
        if tag and "--tag" in toks and toks[toks.index("--tag") + 1] != tag:
            continue
        out.append(int(os.path.basename(d)))
    return out


def api_ok():
    import urllib.request
    try:
        urllib.request.urlopen("http://172.17.0.1:3233/api/v1/", timeout=3)
        return True
    except Exception:
        return False


def load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default="m3r")
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "realtime"))
    ap.add_argument("--log", default=None, help="run log (default: motivation_analysis/logs/fix_<tag>_run.log)")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--sessions", type=int, default=None)
    ap.add_argument("--functions", nargs="*", default=FUNCS)
    ap.add_argument("--policies", nargs="*", default=None, help="fallback when no file exists yet")
    ap.add_argument("--watch", type=float, default=0, help="refresh every N seconds")
    a = ap.parse_args()
    if a.watch:
        while True:
            os.system("clear")
            one(a)
            if one_complete(a):
                return 0
            time.sleep(a.watch)
    return 0 if one(a) else 2


def one_complete(a):
    try:
        return one(a, quiet=True)
    except Exception:
        return False


def one(a, quiet=False):
    log = a.log
    if not log:
        exact = os.path.join(ROOT, "motivation_analysis", "logs", f"fix_{a.tag}_run.log")
        cand = glob.glob(os.path.join(ROOT, "motivation_analysis", "logs", f"fix_{a.tag}_*.log"))
        cand.sort(key=lambda f: os.path.getmtime(f), reverse=True)
        log = exact if os.path.exists(exact) else (cand[0] if cand else "")
    pids = find_pids(a.tag)
    now = time.time()

    files = sorted(glob.glob(os.path.join(a.outdir, f"ow_c_{a.tag}_*_sine.json")))
    data, pols, n_sess = {}, [], a.sessions
    for f in files:
        fn = os.path.basename(f)[len(f"ow_c_{a.tag}_"):-len("_sine.json")]
        d = load(f)
        if d is None:
            print(f"{fn:24} (file locked / being written)")
            continue
        data[fn] = d
        for p in (d.get("policies") or []):
            if p not in pols:
                pols.append(p)
        n_sess = n_sess or d.get("sessions")
    if a.policies:
        for p in a.policies:
            if p not in pols:
                pols.append(p)
    n_sess = n_sess or 2
    funcs = [fn for fn in a.functions if fn in data] + sorted(set(data) - set(a.functions))
    total = len(a.functions) * n_sess * max(len(pols), len(a.policies or []))
    done = 0
    for fn in funcs:
        rows = data[fn].get("rows", [])
        for s in range(n_sess):
            for p in pols:
                if sum(1 for r in rows if r.get("session") == s and r.get("policy") == p) >= a.windows:
                    done += 1

    if not quiet:
        head = f"campaign {a.tag}  ({os.path.relpath(a.outdir, ROOT)}, windows={a.windows}, sessions={n_sess})"
        print(head)
        state = "DONE" if done >= total else f"pid {pids[0]}" if pids else "NOT RUNNING"
        print(f"  {time.strftime('%H:%M:%S')}  api {'ok' if api_ok() else 'DOWN'}  "
              f"{state}  {done}/{total} units ({100.0 * done / max(total, 1):.0f}%)")
        start = proc_start_epoch(pids[0]) if pids else None
        if start and done:
            rate = (now - start) / done
            print(f"  elapsed {fmt_dur(now - start)}  {rate / 60:.1f} min/unit  "
                  f"eta ~{fmt_dur(rate * (total - done))}")
        elif done >= total:
            print("  all units complete")
        print()

    for fn in a.functions:
        if fn not in data:
            print(f"{fn:24} -- no file")
            continue
        rows = data[fn].get("rows", [])
        cells = []
        for s in range(n_sess):
            marks = "".join(
                "o" if sum(1 for r in rows if r.get("session") == s and r.get("policy") == p) >= a.windows
                else "." if not any(r.get("session") == s and r.get("policy") == p for r in rows)
                else str(min(9, sum(1 for r in rows if r.get("session") == s and r.get("policy") == p)))
                for p in pols)
            cells.append(f"s{s}[{marks}]")
        print(f"{fn:24} {' '.join(cells)}   rows={len(rows)}")

    if not quiet:
        print("\nlegend: " + "  ".join(f"{i}={p}" for i, p in enumerate(pols)))
        probes = {}
        last = ""
        if os.path.exists(log):
            for line in open(log, errors="ignore"):
                m = PROBE_RE.search(line)
                if m:
                    probes[m.group(1)] = probes.get(m.group(1), 0) + int(m.group(2))
                if line.strip():
                    last = line.strip()
        print(f"\n{'policy':20}{'R':>7}{'succ':>6}{'lat':>8}{'p95':>8}{'cold':>6}{'probes':>7}{'units':>7}")
        print("  (R/lat/p95/cold = partial means over finished windows; probes = cumulative from the log)")
        for p in pols:
            rs = [r for fn in funcs for r in data[fn].get("rows", []) if r.get("policy") == p]
            if not rs:
                print(f"{p:20}{'-':>7}{'-':>6}{'-':>8}{'-':>8}{'-':>6}{probes.get(p, 0):7}{0:>7}")
                continue
            p95 = [r["p95_lat_ms"] for r in rs if r.get("p95_lat_ms") is not None]
            print(f"{p:20}{avg(r['reward'] for r in rs):7.3f}"
                  f"{avg(r['success'] for r in rs):6.2f}"
                  f"{avg(r['mean_lat_ms'] for r in rs) / 1e3:7.2f}s"
                  f"{avg(p95) / 1e3:7.2f}s"
                  f"{avg(r['cold'] for r in rs):6.1f}{probes.get(p, 0):7}"
                  f"{sum(1 for fn in funcs for s in range(n_sess) if sum(1 for r in data[fn].get('rows', []) if r.get('session') == s and r.get('policy') == p) >= a.windows):>4}/{len(a.functions) * n_sess}")
        if last:
            print(f"\nlast log: {last[:150]}")
    return done >= total


if __name__ == "__main__":
    sys.exit(main())
