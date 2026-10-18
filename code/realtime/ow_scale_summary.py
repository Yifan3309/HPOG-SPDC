"""Aggregate the real-machine scaling run: per function x policy with bootstrap CI."""
import glob
import json
import os
import random

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "realtime")
FUNCS = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
         "xfb_text_encrypt", "xfb_multimedia_resnet"]


def boot_ci(xs, n=2000, seed=0):
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        means.append(sum(rng.choice(xs) for _ in xs) / len(xs))
    means.sort()
    return means[int(0.025 * n)], means[int(0.975 * n)]


def load(fn):
    p = os.path.join(OUT, f"ow_c_{fn}_sine.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def main():
    table = {}
    for fn in FUNCS:
        d = load(fn)
        if not d:
            continue
        by = {}
        for r in d["rows"]:
            by.setdefault(r["policy"], []).append(r)
        table[fn] = {}
        print(f"\n== {fn}  (windows={d['windows']} sessions={d['sessions']})")
        print(f"{'policy':18} {'reward':>16} {'succ':>7} {'lat_ms':>9} {'probes':>7} {'deploys':>8}")
        for pol, rows in sorted(by.items(), key=lambda kv: -sum(r["reward"] for r in kv[1]) / len(kv[1])):
            rw = [r["reward"] for r in rows]
            lo, hi = boot_ci(rw)
            succ = sum(r["success"] for r in rows) / len(rows)
            lat = sum(r["mean_lat_ms"] for r in rows) / len(rows)
            probes = sum(r.get("probe_invocations", 0) for r in rows)
            deploys = sum(r.get("deploy_count", 0) for r in rows)
            table[fn][pol] = {"reward": sum(rw) / len(rw), "ci95": [lo, hi],
                              "success": succ, "lat_ms": lat,
                              "probes": probes, "deploys": deploys, "n": len(rows)}
            print(f"{pol:18} {sum(rw)/len(rw):+.3f} [{lo:+.3f},{hi:+.3f}] "
                  f"{succ:7.3f} {lat:9.0f} {probes:7d} {deploys:8d}")
    out = os.path.join(OUT, "ow_scale_summary.json")
    json.dump(table, open(out, "w"), indent=1, ensure_ascii=False)
    print("\n写盘:", out)


if __name__ == "__main__":
    main()
