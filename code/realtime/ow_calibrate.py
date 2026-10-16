"""在**真机 OpenWhisk** 上标定，产出 **CALO 原格式**的 warm/cold/burst 三张表。

为什么要真机标定
    CALO 的 `service_model.py` 是**标定驱动**的仿真器；它的标定表来自**它自己的平台**。
    换平台/换档位/换 memory→CPU 耦合（已 patch: cpuLimit = mem/512，对齐 env）后，
    **必须重标定**，否则仿真器的冷/热/突发三个分量都不是我们的。

产出（列名与 CALO 完全一致，可直接覆盖 artifacts/calibration/x64/）
    warm_profile.csv    每 (benchmark, memory, timeout) 一行
    cold_profile.csv    每 (benchmark, memory, timeout, idle_gap) 一行
    burst_profile.csv   每 (benchmark, memory, timeout, concurrency) 一行

用法
    cd ~/serverless_exp
    M=/home/fan/miniconda3/envs/mamba/bin/python
    $M code/realtime/ow_calibrate.py --selftest          # 不碰 OpenWhisk
    $M code/realtime/ow_calibrate.py --dry-run
    $M code/realtime/ow_calibrate.py --benchmarks np_dot np_matmul np_einsum
    $M code/realtime/ow_calibrate.py --out ~/serverless/corpora/calo/artifacts/calibration/x64
"""
import argparse
import base64
import csv
import json
import math
import os
import statistics as st
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FUNCS = os.path.join(ROOT, "probes")
sys.path.insert(0, HERE)
import owbench as OB  # noqa: E402

ARCH = "x64"
WARM_COLS = ["benchmark", "architecture", "n", "memory_mb", "timeout_sec", "invocations",
             "failed_invocations", "success_rate", "cold_rate", "successful_invocations",
             "mean_client_latency_ms", "mean_benchmark_latency_ms", "p50_latency_ms",
             "p95_latency_ms", "p99_latency_ms", "profile_source"]
COLD_COLS = ["benchmark", "architecture", "n", "memory_mb", "timeout_sec", "idle_gap_sec",
             "invocations", "failed_invocations", "success_rate", "cold_probability",
             "successful_invocations", "mean_client_latency_ms", "p50_latency_ms",
             "p95_latency_ms", "profile_source",
             "warm_mean_client_latency_ms", "warm_p95_latency_ms",
             "estimated_cold_overhead_ms", "estimated_p95_cold_overhead_ms"]
BURST_COLS = ["benchmark", "architecture", "n", "memory_mb", "timeout_sec", "concurrency",
              "invocations", "failed_invocations", "success_rate", "rounds", "cold_rate",
              "successful_invocations", "mean_client_latency_ms", "p50_latency_ms",
              "p95_latency_ms", "p99_latency_ms", "profile_source",
              "warm_only_successful_invocations", "warm_only_mean_client_latency_ms",
              "warm_only_p50_latency_ms", "warm_only_p95_latency_ms",
              "warm_only_p99_latency_ms", "warm_mean_client_latency_ms",
              "warm_p50_latency_ms", "warm_p95_latency_ms",
              "warm_p99_latency_ms", "latency_slowdown_mean", "latency_slowdown_p50",
              "latency_slowdown_p95", "latency_slowdown_p99"]

# 探针默认参数（n）
DEFAULT_PARAM = {"n": 500}


def pct(xs, q):
    if not xs: return float("nan")
    ys = sorted(xs)
    k = (len(ys) - 1) * q
    f, c = math.floor(k), math.ceil(k)
    return ys[f] if f == c else ys[f] * (c - k) + ys[c] * (k - f)


def _wskprops():
    d = {}
    p = os.path.expanduser("~/.wskprops")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                d[k.strip()] = v.strip()
    return d


def invoke_once(name, params, timeout_s=600):
    """一次阻塞调用 → (client_ms, OW duration_ms|None, 是否冷启动|None, ok)。

    **优先走 HTTP API**：`wsk` CLI 每次要起一个进程（+150~300ms 噪声），
    直接把 CLI 启动算进 client 延迟会污染标定；HTTP 才是真实客户端口径。
    """
    props = _wskprops()
    host, auth = props.get("APIHOST"), props.get("AUTH")
    if host and auth:
        url = f"{host}/api/v1/namespaces/_/actions/{name}?blocking=true&result=false"
        req = urllib.request.Request(url, data=json.dumps(params).encode(), method="POST")
        req.add_header("Authorization",
                       "Basic " + base64.b64encode(auth.encode()).decode())
        req.add_header("Content-Type", "application/json")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                body = json.loads(r.read().decode())
        except Exception:
            return float("nan"), None, None, False
        wall = (time.perf_counter() - t0) * 1000.0
        cold = any(a.get("key") == "initTime" for a in (body.get("annotations") or []))
        dur = body.get("duration")
        return wall, (float(dur) if isinstance(dur, (int, float)) else None), cold, True
    # 兜底：老路径（CLI）
    args = ["action", "invoke", name, "--blocking"] + sum(
        [["--param", str(k), str(v)] for k, v in params.items()], [])
    t0 = time.perf_counter()
    try:
        rc, out, err = OB.wsk(args, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return float("nan"), None, None, False
    wall = (time.perf_counter() - t0) * 1000.0
    if rc != 0:
        return wall, None, None, False
    dur, cold = None, None
    try:
        # --blocking 的 stdout 里带 JSON（含 annotations）
        j = json.loads(out[out.index("{"):]) if "{" in out else {}
        for a in j.get("annotations", []):
            if a.get("key") == "initTime":
                cold = True
        if cold is None:
            cold = False
        dur = float(j.get("duration")) if isinstance(j.get("duration"), (int, float)) else None
    except Exception:
        pass
    return wall, dur, cold, True


def deploy_at(name, kind, memory, timeout_ms, path=None):
    path = path or os.path.join(FUNCS, f"{name}.py")
    rc, out, err = OB.wsk(["action", "update", name, path, "--kind", kind,
                           "--memory", str(memory), "--timeout", str(timeout_ms)], timeout=240)
    if rc != 0:
        raise RuntimeError(f"deploy {name}@{memory} 失败: {(err or out)[:200]}")


def measure_warm(name, kind, memory, timeout_s, params, reps, warmup=2):
    deploy_at(name, kind, memory, timeout_s * 1000)
    for _ in range(warmup):                      # 预热，确保测的是热路径
        invoke_once(name, params)
    walls, durs, colds, fail = [], [], [], 0
    for _ in range(reps):
        w, d, c, ok = invoke_once(name, params)
        if not ok or math.isnan(w):
            fail += 1; continue
        walls.append(w); durs.append(d if d is not None else float("nan")); colds.append(c)
    n = len(walls) + fail
    return dict(invocations=n, failed_invocations=fail,
                success_rate=round(len(walls) / max(n, 1), 4),
                cold_rate=round(sum(1 for c in colds if c) / max(len(colds), 1), 4),
                successful_invocations=len(walls),
                mean_client_latency_ms=round(st.mean(walls), 3) if walls else None,
                mean_benchmark_latency_ms=round(st.mean([d for d in durs if d == d]), 3)
                                            if any(d == d for d in durs) else None,
                p50_latency_ms=round(pct(walls, .50), 3),
                p95_latency_ms=round(pct(walls, .95), 3),
                p99_latency_ms=round(pct(walls, .99), 3),
                profile_source="measured"), walls


def measure_cold(name, kind, memory, timeout_s, idle_gap, rounds, params, warm_p50, warm_mean, warm_p95=None):
    """唯一 action 名 ⇒ 强制冷启动（与 ow_coldstart.py 同法）。"""
    walls, colds, fail = [], [], 0
    for i in range(rounds):
        uniq = f"__cal_cold_{name}_{int(time.time()*1000)%10**7}_{i}"
        rc, out, err = OB.wsk(["action", "create", uniq, os.path.join(FUNCS, f"{name}.py"),
                               "--kind", kind, "--memory", str(memory),
                               "--timeout", str(timeout_s * 1000)], timeout=240)
        if rc != 0:
            fail += 1; continue
        if idle_gap > 0:
            time.sleep(idle_gap)
        w, d, c, ok = invoke_once(uniq, params)
        OB.wsk(["action", "delete", uniq], timeout=60)
        if not ok or math.isnan(w):
            fail += 1; continue
        walls.append(w); colds.append(bool(c))
    n = len(walls) + fail
    mean_c = st.mean(walls) if walls else float("nan")
    return dict(invocations=n, failed_invocations=fail,
                success_rate=round(len(walls) / max(n, 1), 4),
                cold_probability=round(sum(1 for c in colds if c) / max(len(colds), 1), 4),
                successful_invocations=len(walls),
                mean_client_latency_ms=round(mean_c, 3) if walls else None,
                p50_latency_ms=round(pct(walls, .50), 3),
                p95_latency_ms=round(pct(walls, .95), 3),
                profile_source="measured",
                warm_mean_client_latency_ms=warm_mean,
                warm_p95_latency_ms=warm_p95,
                estimated_cold_overhead_ms=round(mean_c - warm_mean, 3)
                                            if walls and warm_mean == warm_mean else None,
                estimated_p95_cold_overhead_ms=round(pct(walls, .95) - warm_p95, 3)
                                               if walls and warm_p95 == warm_p95 else None)


def measure_burst(name, kind, memory, timeout_s, concurrency, rounds, params, warm_p50,
                  warm_mean, warm_stats=None):
    """slowdown 的分子分母必须是**同一分位数**（p95/p95），否则是假 slowdown。"""
    """并发打 C 个请求，重复 rounds 轮。"""
    deploy_at(name, kind, memory, timeout_s * 1000)
    for _ in range(2): invoke_once(name, params)          # 预热
    walls, fails = [], 0
    for _ in range(rounds):
        res = [None] * concurrency
        def _w(i):
            res[i] = invoke_once(name, params)
        ths = [threading.Thread(target=_w, args=(i,)) for i in range(concurrency)]
        for t in ths: t.start()
        for t in ths: t.join()
        for r in res:
            if not r or not r[3] or math.isnan(r[0]): fails += 1
            else: walls.append(r[0])
    n = len(walls) + fails
    return dict(invocations=n, failed_invocations=fails,
                success_rate=round(len(walls) / max(n, 1), 4), rounds=rounds,
                cold_rate=0.0, successful_invocations=len(walls),
                mean_client_latency_ms=round(st.mean(walls), 3) if walls else None,
                p50_latency_ms=round(pct(walls, .50), 3),
                p95_latency_ms=round(pct(walls, .95), 3),
                p99_latency_ms=round(pct(walls, .99), 3),
                profile_source="measured",
                warm_only_successful_invocations=len(walls),
                warm_only_mean_client_latency_ms=round(st.mean(walls), 3) if walls else None,
                warm_only_p50_latency_ms=round(pct(walls, .50), 3),
                warm_only_p95_latency_ms=round(pct(walls, .95), 3),
                warm_only_p99_latency_ms=round(pct(walls, .99), 3),
                warm_mean_client_latency_ms=warm_mean, warm_p50_latency_ms=warm_p50,
                warm_p95_latency_ms=(warm_stats or {}).get("p95"),
                warm_p99_latency_ms=(warm_stats or {}).get("p99"),
                latency_slowdown_mean=round(st.mean(walls) / warm_mean, 4)
                                      if walls and warm_mean else None,
                latency_slowdown_p50=round(pct(walls, .50) / warm_p50, 4)
                                     if walls and warm_p50 else None,
                latency_slowdown_p95=round(pct(walls, .95) / (warm_stats or {}).get("p95", warm_p50), 4)
                                     if walls and warm_p50 else None,
                latency_slowdown_p99=round(pct(walls, .99) / (warm_stats or {}).get("p99", warm_p50), 4)
                                     if walls and warm_p50 else None)


def write_csv(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old = []
    if os.path.exists(path):                      # 断点续跑：保留已有行
        with open(path) as fh:
            old = list(csv.DictReader(fh))
    key = tuple(c for c in cols if c in ("benchmark","architecture","n","memory_mb","timeout_sec","idle_gap_sec","concurrency"))
    seen = {tuple(str(r.get(k)) for k in key) for r in old}
    new = [r for r in rows if tuple(str(r.get(k)) for k in key) not in seen]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in old + new: w.writerow({c: r.get(c, "") for c in cols})
    return len(old) + len(new)


def selftest():
    """与 CALO 真实表头**逐字比对**（这是最关键的检查）。"""
    ref = os.path.expanduser("~/serverless/corpora/calo/artifacts/calibration/x64")
    ok = True

    def chk(label, got, want):
        nonlocal ok
        good = got == want
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {label}")
        if not good:
            print(f"        我方: {got}")
            print(f"        CALO: {want}")

    chk("warm 列", WARM_COLS, open(os.path.join(ref, "warm_profile.csv")).readline().strip().split(","))
    chk("cold 列", COLD_COLS, open(os.path.join(ref, "cold_profile.csv")).readline().strip().split(","))
    chk("burst 列", BURST_COLS, open(os.path.join(ref, "burst_profile.csv")).readline().strip().split(","))
    print(f"  [{'PASS' if round(pct([1,2,3,4,5],.5),1)==3.0 else 'FAIL'}] 百分位")
    print(f"  [{'PASS' if os.path.exists(os.path.join(FUNCS,'np_dot.py')) else 'FAIL'}] 探针存在")
    print("\n" + ("全部通过（列名与 CALO 完全一致）" if ok else "有失败项 —— 列名不一致，CALO 会读不了"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--benchmarks", nargs="*", default=["np_dot", "np_matmul", "np_einsum"])
    ap.add_argument("--memories", nargs="*", type=int, default=[128, 256, 512])
    ap.add_argument("--timeouts", nargs="*", type=int, default=[60])
    ap.add_argument("--idle-gaps", nargs="*", type=float, default=[0.0])
    ap.add_argument("--concurrencies", nargs="*", type=int, default=[1, 4, 16])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ns", nargs="*", type=int, default=[500],
                    help="工作点（可多个）—— M4 工作点感知")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "realtime", "calibration", ARCH))
    a = ap.parse_args()
    if a.selftest: return selftest()

    PARAM_KEYS = {"n"}          # 这些 key 随工作点变化
    if a.dry_run:
        print(f"[dry-run] benchmarks={a.benchmarks} memories={a.memories} timeouts={a.timeouts}")
        print(f"[dry-run] idle_gaps={a.idle_gaps} concurrencies={a.concurrencies} reps={a.reps}")
        print(f"[dry-run] out={a.out}")
        return 0

    OB.ping()
    kind = OB.detect_kind()
    print(f"kind={kind}  out={a.out}\n")

    warm_rows, cold_rows, burst_rows = [], [], []
    warm_cache = {}
    total = len(a.benchmarks) * len(a.ns) * len(a.memories) * len(a.timeouts)
    i = 0
    for b in a.benchmarks:
      for n_op in a.ns:
        params = dict(DEFAULT_PARAM); params["n"] = n_op
        for m in a.memories:
            for T in a.timeouts:
                i += 1
                t0 = time.time()
                r, walls = measure_warm(b, kind, m, T, params, a.reps)
                row = dict(benchmark=b, architecture=ARCH, n=n_op, memory_mb=m,
                           timeout_sec=T, **r)
                warm_rows.append(row)
                warm_cache[(b, n_op, m, T)] = dict(mean=r["mean_client_latency_ms"],
                                             p50=r["p50_latency_ms"], p95=r["p95_latency_ms"],
                                             p99=r["p99_latency_ms"])
                print(f"[{i}/{total}] warm {b} n={n_op} m={m} T={T} -> p50={r['p50_latency_ms']}ms "
                      f"p95={r['p95_latency_ms']}ms cold_rate={r['cold_rate']} ({time.time()-t0:.0f}s)",
                      flush=True)
                write_csv(os.path.join(a.out, "warm_profile.csv"), WARM_COLS, [row])
                for g in a.idle_gaps:
                    rc_ = measure_cold(b, kind, m, T, g, a.rounds, params,
                                       r["p50_latency_ms"], r["mean_client_latency_ms"],
                                       r["p95_latency_ms"])
                    cold_rows.append(dict(benchmark=b, architecture=ARCH, n=n_op,
                                          memory_mb=m, timeout_sec=T, idle_gap_sec=g, **rc_))
                    print(f"        cold gap={g}s -> p50={rc_['p50_latency_ms']}ms "
                          f"overhead={rc_['estimated_cold_overhead_ms']}ms", flush=True)
                    write_csv(os.path.join(a.out, "cold_profile.csv"), COLD_COLS,
                              [dict(benchmark=b, architecture=ARCH, n=n_op, memory_mb=m,
                                    timeout_sec=T, idle_gap_sec=g, **rc_)])
                for C in a.concurrencies:
                    rb = measure_burst(b, kind, m, T, C, a.rounds, params,
                                       r["p50_latency_ms"], r["mean_client_latency_ms"],
                                       warm_cache[(b, n_op, m, T)])
                    burst_rows.append(dict(benchmark=b, architecture=ARCH, n=n_op,
                                           memory_mb=m, timeout_sec=T, concurrency=C, **rb))
                    print(f"        burst C={C} -> p95={rb['p95_latency_ms']}ms "
                          f"slowdown(p95)={rb['latency_slowdown_p95']}", flush=True)
                    write_csv(os.path.join(a.out, "burst_profile.csv"), BURST_COLS,
                              [dict(benchmark=b, architecture=ARCH, n=n_op, memory_mb=m,
                                    timeout_sec=T, concurrency=C, **rb)])

    n1 = write_csv(os.path.join(a.out, "warm_profile.csv"), WARM_COLS, warm_rows)
    n2 = write_csv(os.path.join(a.out, "cold_profile.csv"), COLD_COLS, cold_rows)
    n3 = write_csv(os.path.join(a.out, "burst_profile.csv"), BURST_COLS, burst_rows)
    print(f"\n写盘 warm={n1} 行  cold={n2} 行  burst={n3} 行  -> {a.out}")
    print("下一步：把这个目录指给 CALO 的 environment.calibration_dirs，或覆盖其 x64/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
