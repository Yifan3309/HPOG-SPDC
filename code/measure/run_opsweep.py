"""Operating-point sweep (cpuset protocol) —— Finding 1 的**直接证据**。

问题：论文主张"资源标签依赖工作点（input size）"。现有证据只有
      ① Fig.1 的单个函数（np_dot）② 8.4% 的 test-retest 翻转率（那是**测量噪声**，不是 n 依赖）。
本脚本补的是**缺的那一个量**：在**同一 cpuset 协议**下，对公共层每个函数测
**3–5 个工作点**，报"标签在自身工作点范围内翻转的函数比例"，以及翻转发生在哪个区间。

协议（与 docs/PROTOCOL.md / run_all.py 完全一致）：
    cpuset 0    + 钉线程 1 → t1      core = t1/t4 ≥ 1.3
    cpuset 0-3  + 钉线程 4 → t4

工作点定义（逐语料不同，脚本自动处理）：
    xfbench / functionbench / sebs(res 类)   → 数值 n（围绕既定 n 的几何梯度）
    xfbench 其实是 (xfb 类)                  → 输入档 samples/{small,medium,large}
    语义固定的函数（如 fb_face_detection）    → 事件不随 n 变，multi 会是平的（脚本如实记录）

用法：
    python3 code/measure/run_opsweep.py --selftest          # 不碰 docker
    python3 code/measure/run_opsweep.py --dry-run --limit 3
    python3 code/measure/run_opsweep.py --corpus xfbench
    python3 code/measure/run_opsweep.py --only fb_matmul np_dot
    REPS=3 python3 code/measure/run_opsweep.py              # 全量（公共层 + 探针）
    python3 code/measure/run_opsweep.py --reduce            # 只重算汇总

产出：
    results/raw/opsweep.jsonl   逐条追加，可断点续跑（一行 = 一个 (函数, 工作点)）
    results/eval/opsweep.json   汇总：逐函数标签序列 + 翻转率（按语料分层）
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from paths import RESULTS, ROOT                # noqa: E402
from targets import all_targets                # noqa: E402
import run_all as RA                           # noqa: E402  (复用 measure / write_event)

TH = 1.3                                       # core 判据，与数据集一致
MULTS = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0)  # res 类：围绕既定 n 的几何梯度（加密）
BUCKETS = ("small", "medium", "large")         # xfb 类：输入档即工作点
MIN_POINTS = 3

OUT_RAW = os.path.join(RESULTS, "opsweep.jsonl")                  # results/raw/opsweep.jsonl
OUT_SUM = os.path.join(ROOT, "results", "eval", "opsweep.json")   # results/eval/opsweep.json
RAWM = os.path.join(RESULTS, "raw", "measurements.jsonl")


# ---------------------------------------------------------------- 工作点
def n_points(n, min_points=MIN_POINTS):
    """围绕既定 n 的几何梯度；点太少（n 很小）时向上补，保证 >= min_points。"""
    pts = sorted({max(1, int(round(n * m))) for m in MULTS})
    k = 2
    while len(pts) < min_points:
        pts = sorted(set(pts) | {max(1, n * k)})
        k *= 2
    return pts


def ops_for(t):
    """返回 [(op_kind, op_value), ...]。空列表 = 该目标不可 sweep。"""
    if t.kind == "xfb":
        d = os.path.join(t.path, "samples")
        have = [b for b in BUCKETS if os.path.isdir(os.path.join(d, b))]
        if not have and os.path.isdir(d):
            have = sorted(x for x in os.listdir(d)
                          if os.path.isdir(os.path.join(d, x)) and x != "output")
        return [("bucket", b) for b in have]
    if t.kind == "res":
        return [("n", v) for v in n_points(t.n)]
    return []                                   # sebs 事件文件类：工作点语义固定，跳过


def apply_op(t, kind, val):
    if kind == "bucket":
        t._sample = val
    else:
        t.n = val
    return val


# ---------------------------------------------------------------- 测量
def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def measure_point(t, kind, val, reps, session, reps_res=3):
    """一个工作点：分别在 cpuset=1 / 0-1 / 0-3 下测，返回 multi 与标签。

    res 类（functionbench / sebs / probe）的 driver **一次只跑一遍**，脚本在此
    **重复 reps_res 次取中位数**（降低噪声——翻转率最怕噪声）。
    xfb 类的 adapter 自己会 warmup + reps 次取中位，脚本不再叠加。
    """
    apply_op(t, kind, val)
    evfile = None
    if t.kind == "sebs":
        evfile = RA.write_event(t)
    runs = {1: [], 2: [], 4: []}
    n_rep = reps_res if t.kind == "res" else 1
    for cpus in (1, 2, 4):                 # t2 档：仿真 surrogate 需要 3 点核曲线
        for _ in range(n_rep):
            runs[cpus].append(RA.measure(t, cpus, reps, session, evfile))

    if t.kind == "res":                    # 首样本=冷容器（页缓存/频率爬坡）→ 作 warmup 丢弃
        for cpus in (1, 2, 4):
            if len(runs[cpus]) > 1:
                runs[cpus] = runs[cpus][1:]

    def _walls(x):
        """xfb 类 adapter 会返回逐 rep 列表 wall_all；res 类只返回中位 wall_ms。"""
        ws = x.get("wall_all")
        return [float(v) for v in ws] if ws else [float(x.get("wall_ms", 0.0))]

    wall = {c: [w for x in runs[c] for w in _walls(x)] for c in (1, 2, 4)}
    rss = {c: max(float(x.get("maxrss_kb", 0)) for x in runs[c]) for c in (1, 2, 4)}
    t1, t2, t4 = _median(wall[1]), _median(wall[2]), _median(wall[4])
    multi = (t1 / t4) if t4 else None
    return dict(
        name=t.name, corpus=t.corpus, op_kind=kind, op=val,
        t1_ms=t1, t2_ms=t2, t4_ms=t4, multi=multi,
        t1_all=[round(v, 2) for v in wall[1]], t4_all=[round(v, 2) for v in wall[4]],
        rss1_mb=round(rss[1] / 1024, 2), rss4_mb=round(rss[4] / 1024, 2),
        label_core=(multi is not None and multi >= TH),
        low_signal=(t1 < RA.MIN_SIGNAL_MS),
        session=session, reps=reps, reps_res=n_rep, backend=RA.BACKEND)


def done_set():
    """已完成 (name, op, session) —— 断点续跑。"""
    s = set()
    if os.path.exists(OUT_RAW):
        for line in open(OUT_RAW):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("error"):
                s.add((r["name"], str(r["op"]), r.get("session", 1)))
    return s


# ---------------------------------------------------------------- 汇总
def reduce_():
    if not os.path.exists(OUT_RAW):
        print(f"（没有 {OUT_RAW}，先跑一次 sweep）")
        return 1
    rows = [json.loads(l) for l in open(OUT_RAW) if l.strip()]
    bad = [r for r in rows if r.get("error") or "label_core" not in r]
    rows = [r for r in rows if not r.get("error") and "label_core" in r]
    if bad:
        print(f"（跳过 {len(bad)} 条无效/报错记录）")
    by = {}
    for r in rows:                              # 同名同 op 取最后一次
        by.setdefault(r["name"], {})[str(r["op"])] = r
    per = []
    for name, ops in sorted(by.items()):
        o = sorted(ops.values(), key=lambda x: x["op"])
        labs = {x["label_core"] for x in o}
        per.append(dict(name=name, corpus=o[0]["corpus"], n_ops=len(o),
                        ops=[dict(op=x["op"], multi=None if x["multi"] is None else round(x["multi"], 3),
                                  label=x["label_core"]) for x in o],
                        flip=(len(labs) > 1) if len(o) >= 2 else None))
    agg = {}
    for c in sorted({p["corpus"] for p in per}):
        s = [p for p in per if p["corpus"] == c and p["n_ops"] >= 2]
        f = [p for p in s if p["flip"]]
        agg[c] = dict(functions_ge2_ops=len(s), functions_flipping=len(f),
                      flip_rate=(round(len(f) / len(s), 4) if s else None))
    allf = [p for p in per if p["n_ops"] >= 2]
    agg["ALL"] = dict(functions_ge2_ops=len(allf),
                      functions_flipping=sum(1 for p in allf if p["flip"]),
                      flip_rate=(round(sum(1 for p in allf if p["flip"]) / len(allf), 4)
                                 if allf else None))
    out = dict(threshold=TH, per_function=per, by_corpus=agg)
    os.makedirs(os.path.dirname(OUT_SUM), exist_ok=True)
    json.dump(out, open(OUT_SUM, "w"), indent=1)
    print(f"\n{'corpus':14s} {'fns(>=2 ops)':>13s} {'flipping':>9s} {'rate':>7s}")
    for c, a in agg.items():
        print(f"{c:14s} {a['functions_ge2_ops']:>13d} {a['functions_flipping']:>9d} "
              f"{(a['flip_rate'] if a['flip_rate'] is not None else float('nan')):>7.2f}")
    print(f"\n写盘: {OUT_SUM}")
    return 0


# ---------------------------------------------------------------- selftest
def selftest():
    ok = True

    def chk(label, got, want):
        nonlocal ok
        good = got == want
        ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {label}: got={got} want={want}")

    chk("n_points(1500) 至少 3 点", len(n_points(1500)) >= 3, True)
    chk("n_points(1500) 单调", n_points(1500), sorted(n_points(1500)))
    chk("n_points(1) 至少 3 点", len(n_points(1)) >= 3, True)
    chk("n_points 无 0", all(v >= 1 for v in n_points(1)), True)

    ts = all_targets()
    xfb = [t for t in ts if t.corpus == "xfbench"]
    fb = [t for t in ts if t.corpus == "functionbench"]
    se = [t for t in ts if t.corpus == "sebs" and t.kind == "sebs"]
    chk("xfb 目标存在", len(xfb) > 0, True)
    chk("xfb 工作点 = 输入档", all(k == "bucket" for k, _ in ops_for(xfb[0])), True)
    chk("functionbench 工作点 = 数值 n", all(k == "n" for k, _ in ops_for(fb[0])), True)
    chk("sebs(事件文件类) 跳过", ops_for(se[0]) if se else [], [])
    chk("可达 swept 函数数 > 30", sum(1 for t in ts if len(ops_for(t)) >= 2) > 30, True)
    print(f"\n{'全部通过' if ok else '有失败项'}（可达 sweep 目标 "
          f"{sum(1 for t in ts if len(ops_for(t)) >= 2)} 个）")
    return 0 if ok else 1


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reduce", action="store_true", help="只重算汇总")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--corpus", default=None, help="xfbench/functionbench/sebs/probe")
    ap.add_argument("--public", action="store_true",
                    help="只跑公共层（xfbench + functionbench + sebs）—— 评审 P0 要的正是这个")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 个目标（冒烟）")
    ap.add_argument("--session", type=int, default=int(os.environ.get("SESSION", "1")))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--reps-res", type=int, default=int(os.environ.get("REPS_RES", "4")),
                    help="res 类每个配置重复几次（首个冷容器样本丢弃，默认 4→3 有效；xfb 类不受影响）")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.reduce:
        return reduce_()

    reps = int(os.environ.get("REPS", "3"))
    RA.DRY = a.dry_run
    ts = all_targets()
    if a.public:
        ts = [t for t in ts if t.corpus in ("xfbench", "functionbench", "sebs")]
    if a.corpus:
        ts = [t for t in ts if t.corpus == a.corpus]
    if a.only:
        ts = [t for t in ts if t.name in set(a.only)]
    ts = [t for t in ts if len(ops_for(t)) >= 2]
    if a.limit:
        ts = ts[:a.limit]

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    done = set() if (a.force or a.dry_run) else done_set()
    n_pts = sum(len(ops_for(t)) for t in ts)
    print(f"session={a.session} reps={reps} reps_res={a.reps_res} 后端={RA.BACKEND} image={RA.IMAGE}")
    if RA.BACKEND != "docker":
        print("⚠️  后端不是 docker：主机 python 缺 igraph/onnxruntime/pyaes/chameleon/boto3 等，"
              "会丢 ~13 个公共目标（fb_chameleon/fb_pyaes/sebs_*/xfb_multimedia_* 等）。")
        print("    除非你明确知道自己在做什么，请用默认的 docker 后端（不要设 BACKEND）。")
    print(f"目标={len(ts)} 函数  测量点={n_pts}（每点 3 个核档 1/2/4）  已完成={len(done)}")
    print(f"{'name':30s} {'op':>10s} {'t1_ms':>10s} {'t4_ms':>10s} {'multi':>7s} {'label':>6s}")

    os.makedirs(os.path.dirname(OUT_RAW), exist_ok=True)
    for t in ts:
        for kind, val in ops_for(t):
            if (t.name, str(val), a.session) in done:
                continue
            t0 = time.time()
            try:
                rec = measure_point(t, kind, val, reps, a.session, a.reps_res)
            except Exception as e:
                rec = dict(name=t.name, corpus=t.corpus, op_kind=kind, op=val,
                           session=a.session, error=str(e)[-160:])
            if not RA.DRY:
                with open(OUT_RAW, "a") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec.get("error"):
                print(f"{t.name:30s} {str(val):>10s}  ERROR {rec['error'][:60]}")
            else:
                print(f"{t.name:30s} {str(val):>10s} {rec['t1_ms']:>10.1f} {rec['t4_ms']:>10.1f} "
                      f"{(rec['multi'] or 0):>7.2f} {str(rec['label_core']):>6s}  {time.time()-t0:.0f}s")
    print("\n（dry-run，未写盘）" if RA.DRY else f"\n写盘: {OUT_RAW}")
    if not RA.DRY:
        reduce_()
    return 0


if __name__ == "__main__":
    sys.exit(main())
