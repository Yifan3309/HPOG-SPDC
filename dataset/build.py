"""数据集构建：把原始测量（results/raw/measurements.jsonl）汇成受管理制品。

    MANIFEST.json   主制品：来源语料 · 协议 · 工作点 · 标签 · **provenance** · test-retest
    functions.csv   人工查阅
    labels.json     下游直接可读（name/path/entry/n/core/mem/multi/rss_mb）

不做任何新测量。标签定义见 docs/PROTOCOL.md。

跑：python3 dataset/build.py [--verify]
"""
import argparse
import csv
import hashlib
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import ROOT, RESULTS                      # noqa: E402

RAW = os.environ.get("RAW", os.path.join(RESULTS, "measurements.jsonl"))
# 输出目录可重定向（OUTDIR=...）；**测试必须重定向**，否则会覆盖真产物
OUTDIR = os.environ.get("OUTDIR", HERE)
OUT_MANIFEST = os.path.join(OUTDIR, "MANIFEST.json")
OUT_CSV = os.path.join(OUTDIR, "functions.csv")
OUT_LABELS = os.path.join(OUTDIR, "labels.json")


def _ensure_outdir():
    os.makedirs(OUTDIR, exist_ok=True)

CORE_TH, MEM_TIER_MB = 1.3, 128.0
VERSION = "v1.0"


def load_raw():
    if not os.path.exists(RAW):
        return []
    rows = []
    for line in open(RAW):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("error"):
            rows.append(r)
    return rows


def aggregate(raw):
    """按 (name, session) 聚成一次测量；再跨 session 汇总。返回 (rows, reliability)。"""
    by = {}
    backends_all = {r.get("backend", "unknown") for r in raw}
    for r in raw:
        by.setdefault(r["name"], {}).setdefault(r["session"], {})[r["cpus"]] = r

    rows, flip_core, flip_mem, multi_sessions = [], 0, 0, 0
    backends = set()
    for name, sessions in sorted(by.items()):
        per_session = []
        for s, cfg in sorted(sessions.items()):
            if 1 not in cfg or 4 not in cfg:
                continue
            t1, t4 = cfg[1]["wall_ms"], cfg[4]["wall_ms"]
            rss = max(cfg[1].get("maxrss_kb", 0), cfg[4].get("maxrss_kb", 0)) / 1024.0
            multi = t1 / t4 if t4 > 0 else None
            per_session.append(dict(session=s, t1=t1, t4=t4, multi=multi, rss_mb=rss,
                                    core=int(multi is not None and multi >= CORE_TH),
                                    mem=int(rss >= MEM_TIER_MB),
                                    low_signal=bool(cfg[1].get("wall_ms", 0) < 20),
                                    meta=cfg[1]))
        if not per_session:
            continue
        t1 = st.median([p["t1"] for p in per_session])
        t4 = st.median([p["t4"] for p in per_session])
        rss = max(p["rss_mb"] for p in per_session)
        multi = t1 / t4 if t4 > 0 else None
        m = per_session[0]["meta"]
        for p_ in per_session:
            backends.add(p_["meta"].get("backend", "unknown"))
        core = int(multi is not None and multi >= CORE_TH)
        mem = int(rss >= MEM_TIER_MB)

        # test-retest：跨 session 的标签一致性
        if len(per_session) > 1:
            multi_sessions += 1
            cs = [p["core"] for p in per_session]
            ms = [p["mem"] for p in per_session]
            if len(set(cs)) > 1:
                flip_core += 1
            if len(set(ms)) > 1:
                flip_mem += 1

        low = any(p_["low_signal"] for p_ in per_session)
        # t@1 过低 ⇒ multi 由噪声主导 ⇒ **core 标签未知(None)**，不能当 0/1 用；
        # mem 只看 RSS，与计时无关，仍然可靠。
        core_lbl = None if low else core
        rows.append(dict(
            name=name, corpus=m["corpus"], path=m["path"], entry=m["entry"], n=m["n"],
            multi=None if multi is None else round(multi, 3), t1=round(t1, 2), t4=round(t4, 2),
            rss_mb=round(rss, 1), core=core_lbl, mem=mem,
            sessions=len(per_session), borderline=bool(1.15 <= (multi or 0) <= 1.45 or 100 <= rss <= 160),
            low_signal=low, core_observed=core,
            protocol="cpuset(core)+rss(mem)",
            provenance=f"results/raw/measurements.jsonl#{name}",
            per_session=[{k: p[k] for k in ("session", "t1", "t4", "multi", "rss_mb", "core", "mem")}
                         for p in per_session]))

    rel = dict(backends=sorted(backends_all | backends),
               functions_with_multiple_sessions=multi_sessions,
               core_flip_rate=None if not multi_sessions else round(flip_core / multi_sessions, 3),
               mem_flip_rate=None if not multi_sessions else round(flip_mem / multi_sessions, 3))
    return rows, rel


def content_hash(rows):
    h = hashlib.sha256()
    for r in sorted(rows, key=lambda x: x["name"]):
        h.update(f"{r['name']}|{r['n']}|{r['multi']}|{r['core']}|{r['mem']}|{r['rss_mb']}".encode())
    return h.hexdigest()[:16]


def verify(rows):
    errs = []
    seen = set()
    for r in rows:
        if r["name"] in seen:
            errs.append(f"重复: {r['name']}")
        seen.add(r["name"])
        if not os.path.exists(os.path.join(ROOT, r["path"])):
            errs.append(f"路径不存在: {r['name']} → {r['path']}")
        if r["core"] is not None and r["multi"] is not None and r["core"] != int(r["multi"] >= CORE_TH):
            errs.append(f"core 与 multi 不自洽: {r['name']}")
        if r["core"] is None and not r.get("low_signal"):
            errs.append(f"core 为 None 但未标 low_signal: {r['name']}")
        if r["mem"] != int(r["rss_mb"] >= MEM_TIER_MB):
            errs.append(f"mem 与 rss 不自洽: {r['name']}")
        if r["sessions"] == 0:
            errs.append(f"无有效 session: {r['name']}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()

    raw = load_raw()
    rows, rel = aggregate(raw)
    errs = verify(rows) if rows else []
    # 后端不可混：docker(cgroup cpuset) 与 native(taskset) 是两种绑核机制
    if len(rel.get("backends", [])) > 1:
        errs.append(f"⚠️ 混用了多种测量后端 {rel['backends']} —— "
                    f"绑核机制不同，数值不可比；请只保留一种后端的结果")

    if a.verify:
        print(f"校验：{len(rows)} 行（原始记录 {len(raw)} 条）")
        if not rows:
            print("  ⚠️ 无数据 —— 先跑 code/measure/run_all.py")
            return 1
        for e in errs:
            print("  ✗", e)
        if not errs:
            print("  ✓ 通过（路径存在 / 标签自洽 / 无重复 / 有 session）")
        print(f"  test-retest: core 翻转率 {rel['core_flip_rate']}, mem 翻转率 {rel['mem_flip_rate']}")
        return 1 if errs else 0

    if not rows:
        print("⚠️ 无测量数据。先跑：")
        print("   ./scripts/fetch_corpora.sh && REPS=3 python3 code/measure/run_all.py")
        return 1

    import collections
    src = collections.Counter(r["corpus"] for r in rows)
    pub = [r for r in rows if r["corpus"] != "probe"]
    manifest = dict(
        version=VERSION, content_hash=content_hash(rows), root=ROOT,
        protocol=dict(
            core=f"cpuset 1 vs 4（钉线程），multi = t1/t4 ≥ {CORE_TH}",
            mem=f"maxrss ≥ {MEM_TIER_MB:.0f} MB（与核数无关）",
            deprecated="--cpus（CFS 配额）会虚高 core 标签，本数据集不使用"),
        backend=rel.get("backends"),
        counts=dict(total=len(rows), public=len(pub), synthetic=src.get("probe", 0),
                    by_corpus=dict(src)),
        class_balance=dict(
            core=sum(r["core"] or 0 for r in rows), mem=sum(r["mem"] for r in rows),
            core_known=sum(1 for r in rows if r["core"] is not None),
            core_public=sum(r["core"] or 0 for r in pub), mem_public=sum(r["mem"] for r in pub),
            core_public_known=sum(1 for r in pub if r["core"] is not None)),
        borderline=[r["name"] for r in rows if r["borderline"]],
        low_signal=[r["name"] for r in rows if r["low_signal"]],
        reliability=rel, functions=rows)
    _ensure_outdir()
    json.dump(manifest, open(OUT_MANIFEST, "w"), indent=2, ensure_ascii=False)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "corpus", "n", "multi", "core", "rss_mb", "mem",
                    "sessions", "borderline", "low_signal", "path"])
        for r in sorted(rows, key=lambda x: (x["corpus"], x["name"])):
            w.writerow([r["name"], r["corpus"], r["n"], r["multi"], r["core"], r["rss_mb"],
                        r["mem"], r["sessions"], r["borderline"], r["low_signal"], r["path"]])

    json.dump([{k: r[k] for k in ("name", "path", "entry", "n", "multi", "rss_mb", "core", "mem")}
               | {"group": r["corpus"]} for r in rows], open(OUT_LABELS, "w"),
              indent=2, ensure_ascii=False)

    print(f"数据集 {VERSION}  hash={manifest['content_hash']}  → {OUTDIR}")
    print(f"  {len(rows)} 个函数（公开 {len(pub)} / 合成 {src.get('probe',0)}）  {dict(src)}")
    cb = manifest["class_balance"]
    print(f"  类别平衡：core {cb['core']}/{cb['core_known']}（另有 "
          f"{len(rows) - cb['core_known']} 个 low_signal ⇒ core 未知）｜mem {cb['mem']}/{len(rows)}")
    print(f"    公开层：core {cb['core_public']}/{cb['core_public_known']}｜mem {cb['mem_public']}/{len(pub)}")
    print(f"  测量后端：{rel.get('backends')}")
    print(f"  test-retest：{rel['functions_with_multiple_sessions']} 个函数有多轮｜"
          f"core 翻转率 {rel['core_flip_rate']}｜mem 翻转率 {rel['mem_flip_rate']}")
    print(f"  borderline {len(manifest['borderline'])} 个｜low_signal {len(manifest['low_signal'])} 个")
    print("写盘：MANIFEST.json / functions.csv / labels.json")
    if errs:
        print("\n⚠️ 校验问题：")
        for e in errs[:8]:
            print("  -", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
