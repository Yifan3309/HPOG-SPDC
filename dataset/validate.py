"""数据集验证 —— 三层，全部可自动重跑。

    L1 结构：provenance 完整 · 路径存在 · 标签与数字自洽 · 无重复 · 协议单一
    L2 可靠性：test-retest 标签翻转率 · 边界带（borderline）· 信噪比（low_signal）
    L3 外部效度：与真机（openwhisk 实测）的对照 —— 若提供参考文件则跑

产物：dataset/reports/validation.md + validation.json

跑：python3 dataset/validate.py [--ow results/raw/ow_real.json]
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from paths import ROOT                               # noqa: E402

IN = os.environ.get("MANIFEST", os.path.join(HERE, "MANIFEST.json"))
REPORTS = os.environ.get("REPORTS_DIR", os.path.join(HERE, "reports"))   # 可重定向（测试用）
CORE_TH, MEM_TIER = 1.3, 128.0


def l1_structure(m):
    errs, warn = [], []
    seen = set()
    for r in m["functions"]:
        if r["name"] in seen:
            errs.append(f"重复函数名: {r['name']}")
        seen.add(r["name"])
        if not os.path.exists(os.path.join(ROOT, r["path"])):
            errs.append(f"路径不存在: {r['name']}")
        # core 允许为 None：t@1 过低时 multi 由噪声主导，标签视为**未知**
        if r["core"] is None:
            if not r.get("low_signal"):
                errs.append(f"core 为 None 但未标 low_signal: {r['name']}")
        elif r["multi"] is not None and r["core"] != int(r["multi"] >= CORE_TH):
            errs.append(f"core 与 multi 不自洽: {r['name']}")
        if r["mem"] != int(r["rss_mb"] >= MEM_TIER):
            errs.append(f"mem 与 rss 不自洽: {r['name']}")
        if r["protocol"] != "cpuset(core)+rss(mem)":
            errs.append(f"协议不单一: {r['name']} → {r['protocol']}")
        if not r.get("provenance"):
            errs.append(f"缺 provenance: {r['name']}")
    if m["counts"]["synthetic"] and m["counts"]["public"] == 0:
        warn.append("公开层为空 —— 主结论将只依赖合成探针（外部效度不足）")
    return dict(name="L1 结构", errors=errs, warnings=warn,
                checks=len(m["functions"]) * 5, passed=not errs)


def l2_reliability(m):
    rel = m["reliability"]
    n_multi = rel["functions_with_multiple_sessions"]
    border = m["borderline"]
    low = m["low_signal"]
    notes = []
    if n_multi == 0:
        notes.append("**未做 test-retest**（每函数只有 1 轮）→ 无法报告标签翻转率。"
                     "跑 `--session 2/3` 的多轮测量后重跑本步。")
    else:
        for ax in ("core", "mem"):
            r = rel[f"{ax}_flip_rate"]
            if r is not None and r > 0.10:
                notes.append(f"{ax} 轴翻转率 **{r:.1%}**（>10%）→ 阈值附近的函数标签不稳，"
                             f"应在论文中单列")
    if border:
        notes.append(f"**{len(border)} 个函数落在边界带**（multi∈[1.15,1.45] 或 rss∈[100,160]MB）："
                     f"{', '.join(border[:8])}{' …' if len(border) > 8 else ''}")
    if low:
        notes.append(f"**{len(low)} 个函数 t@1 < 20 ms** ⇒ 其 **core 标签已置为未知（None）**，"
                     f"不得当作 0/1 使用：{', '.join(low[:8])}{' …' if len(low) > 8 else ''}")
    return dict(name="L2 可靠性", multi_session_functions=n_multi,
                core_flip_rate=rel["core_flip_rate"], mem_flip_rate=rel["mem_flip_rate"],
                borderline=len(border), low_signal=len(low), notes=notes)


def l3_external(m, ow_path):
    """与真机对照：同一函数在 OpenWhisk 上的 core 判定是否一致。"""
    if not ow_path or not os.path.exists(ow_path):
        return dict(name="L3 外部效度", available=False,
                    note="未提供真机参考文件 → 跳过。"
                         "跑 `python3 code/measure/run_real.py` 或传入 --ow <文件> 后重跑。")
    ow = {r["name"]: r for r in json.load(open(ow_path))}
    agree = tot = 0
    mism = []
    for r in m["functions"]:
        o = ow.get(r["name"])
        if not o or "multi" not in o:
            continue
        tot += 1
        a = int(r["multi"] >= CORE_TH)
        b = int(o["multi"] >= CORE_TH)
        if a == b:
            agree += 1
        else:
            mism.append(f"{r['name']}（离线 {r['multi']:.2f} vs 真机 {o['multi']:.2f}）")
    return dict(name="L3 外部效度", available=True, n=tot, agree=agree,
                rate=None if not tot else round(agree / tot, 3), mismatches=mism)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ow", default=os.environ.get("OW_REF"))
    a = ap.parse_args()

    if not os.path.exists(IN):
        print(f"⚠️ 找不到 {IN} —— 先跑 dataset/build.py")
        return 1
    m = json.load(open(IN))

    l1 = l1_structure(m)
    l2 = l2_reliability(m)
    l3 = l3_external(m, a.ow)

    os.makedirs(REPORTS, exist_ok=True)
    json.dump(dict(manifest=m["version"], hash=m["content_hash"], L1=l1, L2=l2, L3=l3),
              open(os.path.join(REPORTS, "validation.json"), "w"), indent=2, ensure_ascii=False)

    lines = [f"# 数据集验证报告", "",
             f"- 数据集版本：`{m['version']}`（content hash `{m['content_hash']}`）",
             f"- 规模：{m['counts']['total']} 个函数（公开 {m['counts']['public']} / "
             f"合成 {m['counts']['synthetic']}）", ""]
    lines += [f"## {l1['name']}", "",
              f"- 检查项：{l1['checks']} 项",
              f"- 结论：{'✅ 通过' if l1['passed'] else '❌ 发现 ' + str(len(l1['errors'])) + ' 个问题'}"]
    lines += [f"  - ✗ {e}" for e in l1["errors"][:10]]
    lines += [f"  - ⚠️ {w}" for w in l1["warnings"]]
    lines += ["", f"## {l2['name']}", "",
              f"- 有多轮的函数：**{l2['multi_session_functions']}**",
              f"- core 标签翻转率：**{l2['core_flip_rate']}**",
              f"- mem 标签翻转率：**{l2['mem_flip_rate']}**",
              f"- 边界带：{l2['borderline']} 个｜低信号：{l2['low_signal']} 个"]
    lines += [f"  - {n}" for n in l2["notes"]]
    lines += ["", f"## {l3['name']}", ""]
    if l3.get("available"):
        lines += [f"- 与真机对照：**{l3['agree']}/{l3['n']}**（{l3['rate']:.1%}）"]
        lines += [f"  - ✗ {x}" for x in l3["mismatches"][:10]]
    else:
        lines += [f"- {l3['note']}"]
    lines += ["", "---", "",
              "> 本报告由 `dataset/validate.py` 自动生成，可随时重跑。",
              "> 论文若引用数据集，须同时报告 L2 的翻转率与边界带规模。"]
    open(os.path.join(REPORTS, "validation.md"), "w").write("\n".join(lines))

    print(f"L1 结构     : {'通过' if l1['passed'] else '✗ ' + str(len(l1['errors'])) + ' 个问题'}")
    print(f"L2 可靠性   : 多轮 {l2['multi_session_functions']} 个｜"
          f"core 翻转率 {l2['core_flip_rate']}｜mem 翻转率 {l2['mem_flip_rate']}｜"
          f"边界 {l2['borderline']}｜低信号 {l2['low_signal']}")
    print(f"L3 外部效度 : " + (f"{l3['agree']}/{l3['n']}" if l3.get("available") else "未提供真机参考，跳过"))
    print(f"报告：{os.path.join(REPORTS,'validation.md')}")
    return 0 if l1["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
