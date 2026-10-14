"""对比两种测量后端（docker/cgroup-cpuset vs native/taskset）的标签一致性。

用法：
    python3 scripts/compare_backends.py <a.jsonl> <b.jsonl>

判定：若 core/mem 标签一致率 ≥ 95%，则换后端**不影响结论**，可放心用 native；
      若 < 95%，说明绑核机制会改变标签，此时才需要考虑换到有 docker 的机器。
"""
import json
import os
import sys

CORE_TH, MEM_TIER = 1.3, 128.0


def agg(path):
    """(name) -> {cpus: 中位 wall/rss}，跨 session 合并。"""
    by = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("error"):
            continue
        by.setdefault(r["name"], {}).setdefault(r["cpus"], []).append(r)
    out = {}
    for name, cfg in by.items():
        if 1 not in cfg or 4 not in cfg:
            continue
        med = lambda xs: sorted(xs)[len(xs) // 2]
        t1 = med([x["wall_ms"] for x in cfg[1]])
        t4 = med([x["wall_ms"] for x in cfg[4]])
        rss = max([x.get("maxrss_kb", 0) for x in cfg[1] + cfg[4]]) / 1024.0
        out[name] = dict(t1=t1, t4=t4, multi=t1 / t4 if t4 else None, rss=rss,
                         core=int(t4 and t1 / t4 >= CORE_TH), mem=int(rss >= MEM_TIER),
                         backend=cfg[1][0].get("backend", "?"))
    return out


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    A, B = agg(sys.argv[1]), agg(sys.argv[2])
    both = sorted(set(A) & set(B))
    if not both:
        print("✗ 两个文件没有共同函数 —— 检查是否用了 --only 且函数名一致")
        return 1
    ok_c = ok_m = 0
    print(f"{'name':30} {'A.multi':>8} {'B.multi':>8} {'Δ':>7} {'core':>9} {'rss Δ':>8} {'mem':>9}")
    for n in both:
        a, b = A[n], B[n]
        dc = "同" if a["core"] == b["core"] else "**翻**"
        dm = "同" if a["mem"] == b["mem"] else "**翻**"
        ok_c += a["core"] == b["core"]
        ok_m += a["mem"] == b["mem"]
        print(f"{n:30} {a['multi']:8.2f} {b['multi']:8.2f} "
              f"{b['multi']-a['multi']:+7.2f} {dc:>9} {b['rss']-a['rss']:+8.1f} {dm:>9}")
    nc, nm = ok_c / len(both), ok_m / len(both)
    print(f"\n共有 {len(both)} 个函数｜后端 A={A[both[0]]['backend']} B={B[both[0]]['backend']}")
    print(f"  core 标签一致 {ok_c}/{len(both)} = {nc:.1%}")
    print(f"  mem  标签一致 {ok_m}/{len(both)} = {nm:.1%}")
    verdict = "✓ 一致（换后端不影响结论，可放心用 native）" if min(nc, nm) >= 0.95 else \
              "✗ 不一致（绑核机制会改变标签 → 需固定用其中一种，或换有 docker 的机器）"
    print(f"\n{verdict}")
    return 0 if min(nc, nm) >= 0.95 else 1


if __name__ == "__main__":
    sys.exit(main())
