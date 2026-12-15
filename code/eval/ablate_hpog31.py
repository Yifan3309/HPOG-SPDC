"""HPOG 特征组消融 —— **31 维口径**（论文口径）。

背景：`code/features.py:vector` 的源布局含 45 个槽位，而**部署的** HPOG
(`code/faasenv/hpog_encoder.py`) 只取 scalar+ops+scale+inter = **31 维**
(STATIC_DIM = 31)，刻意丢弃 14 个库特征。论文的一切数字必须与部署口径一致，
所以本脚本在 **31 维底座**上重跑逐组留一消融，而不是复用 45 维底座的旧结果。

协议（与 `code/eval/ablate_hpog_steps.py` 完全一致，便于对照）：
  - 任务：预测**配置选择的两个二值轴**（core: cpuset multi >= 1.3；
          mem: peak RSS >= 128 MB），不是预测性能/延迟。
  - 模型：LogisticRegression(max_iter=3000, class_weight="balanced") + StandardScaler。
  - 划分：**按函数 leave-one-out**。
  - 指标：两轴 **macro F1**（zero_division=0）。
  - CI：按函数 cluster bootstrap（B=1000，seed=0）的 95% 分位；
        配对差 CI 相对参考变体（部署版 HPOG 31 维）。
  - 池：public = functionbench + sebs + xfbench（33 个函数）；
        full   = 全部有标签行（159，含内部 probe 语料）。

自检：`--verify` 把部署版 HPOG(31) 的结果与冻结的
`results/eval/ablation_hpog_steps.json` 中同一表示（31 维）逐池比对。

用法：
    .venv-gate/bin/python code/eval/ablate_hpog31.py --verify
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(CODE, ".."))
sys.path.insert(0, CODE)
import features  # noqa: E402

OPS, LIBS = features.OPS, features.LIBS
# 源布局: scalar(3) + ops(16) + libs(14) + scale(5) + inter(7) = 45
LAYOUT = {
    "scalar": (0, 3),
    "ops": (3, 3 + len(OPS)),
    "libs": (3 + len(OPS), 3 + len(OPS) + len(LIBS)),
    "scale": (3 + len(OPS) + len(LIBS), 3 + len(OPS) + len(LIBS) + 5),
    "inter": (3 + len(OPS) + len(LIBS) + 5, 45),
}
# **部署的 31 维** = scalar + ops + scale + inter（不含 libs）
DEPLOYED_GROUPS = ("scalar", "ops", "scale", "inter")
B = 1000
SEED = 0
AXES = ["core", "mem"]

# 变体：全部是 31 维表示的子集
VARIANTS = [
    ("HPOG (31)", DEPLOYED_GROUPS),          # 部署版（参考）
    ("-inter (24)", ("scalar", "ops", "scale")),
    ("-scale (26)", ("scalar", "ops", "inter")),
    ("-ops (15)", ("scalar", "scale", "inter")),
    ("-scalar (28)", ("ops", "scale", "inter")),
    ("AST-shape (3)", ("scalar",)),
]
REF = "HPOG (31)"


def cols_of(groups):
    idx = []
    for g in groups:
        lo, hi = LAYOUT[g]
        idx.extend(range(lo, hi))
    return idx


def src_file(path):
    if os.path.isdir(path):
        py = [os.path.join(path, p) for p in sorted(os.listdir(path))
              if p.endswith(".py") and not p.startswith("__")]
        return py[0] if py else None
    return path


def macro_f1(Y, P):
    return float(np.mean([f1_score(Y[:, j], P[:, j], zero_division=0)
                          for j in range(Y.shape[1])]))


def loo_preds(X, Y, groups):
    pred = np.zeros_like(Y)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        for j in range(Y.shape[1]):
            if len(set(Y[tr, j])) < 2:
                pred[te, j] = int(round(Y[tr, j].mean()))
                continue
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=3000,
                                     class_weight="balanced").fit(
                                         sc.transform(X[tr]), Y[tr, j])
            pred[te, j] = clf.predict(sc.transform(X[te]))
    return pred


def _group_index(groups):
    """确定性的 group -> index 映射。

    原脚本用 python 内置 hash()，而 str 的 hash 受 PYTHONHASHSEED 随机化，
    因此同一份数据两次跑出的 CI 端点会差 0.01~0.02。这里改成按名称排序
    的确定性索引，CI 可复现。
    """
    uniq = sorted(set(groups))
    lookup = {g: i for i, g in enumerate(uniq)}
    return np.array([lookup[g] for g in groups])


def boot_macro_ci(P, Y, groups, B=B, seed=SEED):
    rng = np.random.RandomState(seed)
    inv = _group_index(groups)
    by = [np.where(inv == i)[0] for i in range(inv.max() + 1)]
    stats = []
    for _ in range(B):
        pick = rng.randint(len(by), size=len(by))
        s = np.concatenate([by[i] for i in pick])
        stats.append(macro_f1(Y[s], P[s]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def boot_delta_ci(Pa, Pb, Y, groups, B=B, seed=SEED):
    rng = np.random.RandomState(seed)
    inv = _group_index(groups)
    by = [np.where(inv == i)[0] for i in range(inv.max() + 1)]
    d = []
    for _ in range(B):
        pick = rng.randint(len(by), size=len(by))
        s = np.concatenate([by[i] for i in pick])
        d.append(macro_f1(Y[s], Pa[s]) - macro_f1(Y[s], Pb[s]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return (round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3),
            bool(lo > 0 or hi < 0))


def run_pool(tag, rows, cache):
    names = np.array([r["name"] for r in rows])
    Y = np.column_stack([np.array([int(r["core"]) for r in rows]),
                         np.array([int(r.get("mem") or 0) for r in rows])])
    M = np.array([features.vector(cache[r["path"]], r.get("n") or 1)
                   for r in rows], float)
    preds, out = {}, {}
    for vtag, groups in VARIANTS:
        cols = cols_of(groups)
        preds[vtag] = loo_preds(M[:, cols], Y, names)
    for vtag, groups in VARIANTS:
        rec = {"dim": len(cols_of(groups)),
               "groups": list(groups),
               "deployed": vtag == REF}
        rec["macro_f1"] = round(macro_f1(Y, preds[vtag]), 3)
        rec["ci95"] = boot_macro_ci(preds[vtag], Y, names)
        if vtag != REF:
            dm, dlo, dhi, sig = boot_delta_ci(preds[vtag], preds[REF], Y, names)
            rec["delta_vs_hpog31"] = [dm, dlo, dhi]
            rec["delta_sig"] = sig
        out[vtag] = rec
    # chance baseline：多数类
    maj = []
    for j in range(Y.shape[1]):
        vals, cnt = np.unique(Y[:, j], return_counts=True)
        maj.append(int(vals[int(np.argmax(cnt))]))
    P = np.tile(maj, (len(Y), 1))
    out["_chance_macro_f1"] = round(macro_f1(Y, P), 3)
    out["_n_functions"] = int(len(set(names)))
    out["_n_rows"] = int(len(rows))
    print(f"\n===== pool: {tag}  functions={len(set(names))} rows={len(rows)} "
          f"| chance(majority) macro F1 = {out['_chance_macro_f1']} =====")
    print(f"{'variant':16} {'dim':>4} {'macroF1':>8}  {'CI95':>20}  Δ vs HPOG(31)")
    for vtag, _ in VARIANTS:
        r = out[vtag]
        d = r.get("delta_vs_hpog31")
        dstr = (f"{d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]"
                f"{' *' if r.get('delta_sig') else ''}") if d else "   (ref)"
        print(f"{vtag:16} {r['dim']:>4} {r['macro_f1']:>8.3f}  "
              f"[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]  {dstr}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "eval",
                                                    "ablation_hpog31.json"))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    rows_all = [r for r in json.load(open(os.path.join(ROOT, "dataset",
                                                      "labels.json")))
                if r.get("core") is not None]
    for r in rows_all:
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT,
                                                                    r["path"])
        r["path"] = src_file(p)
    rows_all = [r for r in rows_all if r["path"] and os.path.exists(r["path"])]
    cache = {}
    for r in rows_all:
        cache.setdefault(r["path"], features.digest_of(r["path"], r["entry"]))

    public = [r for r in rows_all if r.get("group") in ("functionbench", "sebs",
                                                        "xfbench")]
    meta = {
        "representation": "HPOG (31) = scalar(3) + ops(16) + scale(5) + inter(7)",
        "task": "configuration choice on two binary axes: core (cpuset multi >= 1.3)"
                " and memory (peak RSS >= 128 MB)",
        "model": "LogisticRegression(max_iter=3000, class_weight=balanced)"
                 " + StandardScaler",
        "protocol": "leave-one-function-out",
        "metric": "macro F1 over the two axes",
        "ci": "cluster bootstrap over functions (B=1000, seed=0), 95% percentile",
        "pools": {"public": "functionbench + sebs + xfbench",
                  "full": "all labelled rows (incl. internal probe corpus)"},
        "generated_by": "code/eval/ablate_hpog31.py",
    }
    result = {"meta": meta, "public": run_pool("public", public, cache),
              "full": run_pool("full", rows_all, cache)}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\nwrote {args.out}")

    if args.verify:
        _verify(result)


def _verify(result):
    """与冻结的 45 维底座结果里的同一表示（31 维那一行）逐池比对。"""
    frozen_path = os.path.join(ROOT, "results", "eval",
                               "ablation_hpog_steps.json")
    if not os.path.exists(frozen_path):
        print("[verify] frozen ablation not found, skipped")
        return
    frozen = json.load(open(frozen_path))
    bad = 0
    print("\n[verify] pool/variant              new(f1, ci)        frozen(f1, ci)")
    for pool in ("public", "full"):
        for vtag, ftag in (("HPOG (31)", "-libs"),
                           ("AST-shape (3)", "ast_shape")):
            new = result[pool][vtag]
            old = frozen[pool][ftag]
            # 冻结结果的 CI 用了 python hash() 随机化，端点不可复现；
            # 这里严格比对点估计与维度，CI 只做容差比对。
            ok = (abs(new["macro_f1"] - old["LR"]) < 1e-6
                  and new["dim"] == old["dim"]
                  and max(abs(a - b) for a, b in
                          zip(new["ci95"], old["ci95"])) <= 0.03)
            bad += 0 if ok else 1
            print(f"[verify] {pool:7s} {vtag:15s} "
                  f"({new['macro_f1']:.3f}, {new['ci95']})  "
                  f"({old['LR']:.3f}, {old['ci95']}) dim {new['dim']}=={old['dim']}"
                  f"{'' if ok else '   <-- MISMATCH'}")
    print(f"\n[verify] {'PASS' if bad == 0 else 'FAIL (' + str(bad) + ' mismatches)'}")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
