"""HPOG 逐级消融（带统计）：为 Try-1 的 state 选静态子集。

与 `ablate_hpog.py` 的区别：
  - **带配对 bootstrap 95% CI + 配对显著性**（复用 run_profile_baselines 的口径），
    `ablate_hpog.py` 只报裸 F1（脚本自注"探索，不是结论"）。
  - **逐级**：向后 leave-one-group-out + 向前从最小堆叠。
  - **两个池子**：公开层（诚实主结果）与全池（含 synthetic probe，探索）。
  - **新增免费特征** F1/F4/F5（digest 已有或可派生，无需读图）：
      F1 graph/data-flow 密度：n_edges、n_data_edges、data_edge_ratio
      F4 size_known_ratio = n_size_known / n_ops
      F5 结构多样性：n_distinct_ops、n_distinct_libs
  - 标签口径与既有制品一致：core = r["core"]（cpuset multi≥1.3），mem = r["mem"]（rss≥128MB）。

用法：
    .venv-gate/bin/python code/eval/ablate_hpog_steps.py
    # 需 numpy + scikit-learn
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
import features  # noqa: E402

OPS, LIBS = features.OPS, features.LIBS
# features.vector 布局（3 scalar + 16 ops + 14 libs + 5 scale + 7 inter = 45）
SL = {
    "scalar": (0, 3),
    "ops": (3, 3 + len(OPS)),
    "libs": (3 + len(OPS), 3 + len(OPS) + len(LIBS)),
    "scale": (3 + len(OPS) + len(LIBS), 3 + len(OPS) + len(LIBS) + 5),
    "inter": (3 + len(OPS) + len(LIBS) + 5, 45),
}
GROUPS = ["scalar", "ops", "libs", "scale", "inter"]
BASE_DIM = 45
AXES = ["core", "mem"]
B = 1000
SEED = 0

CLFS = {
    "LR": lambda: LogisticRegression(max_iter=3000, class_weight="balanced"),
    "GBM": lambda: GradientBoostingClassifier(random_state=0),
    "RF": lambda: RandomForestClassifier(n_estimators=60, random_state=0),
}
PRIMARY = "LR"


def src_file(path):
    if os.path.isdir(path):
        py = [f for f in sorted(os.listdir(path)) if f.endswith(".py") and not f.startswith("__")]
        return os.path.join(path, py[0]) if py else None
    return path


def extra_feats(d):
    """F1/F4/F5（免费：digest 已有或派生）。"""
    ne, nde = d.get("n_edges", 0), d.get("n_data_edges", 0)
    n_ops = max(d["n_ops"], 1)
    return [
        ne, nde, nde / max(ne, 1),                            # F1
        d["n_size_known"] / n_ops,                            # F4
        len(d["op_types"]), len(d["libs"]),                   # F5
    ]


def cols_of(keeps):
    idx = []
    for k in keeps:
        lo, hi = SL[k]
        idx.extend(range(lo, hi))
    return idx


# 变体：返回列索引选择器（在 base45 + extras 的拼接矩阵上）
# extras 列 = base45..base45+7
EX = {"F1": [BASE_DIM, BASE_DIM + 1, BASE_DIM + 2],
      "F4": [BASE_DIM + 3],
      "F5": [BASE_DIM + 4, BASE_DIM + 5]}
# 次要分类器只跑这些"关键"变体（控制拟合量；主分类器 LR 跑全部）
KEY = {"full45", "full45+all", "-scale", "-inter", "-libs", "-ops",
       "+extras", "only_F1", "only_F4", "only_F5",
       "ops", "scalar+ops", "scalar+ops+inter", "ops+inter", "scalar+ops+libs"}


def build_variants():
    """(tag, 列索引列表) 有序列表。"""
    all_base = cols_of(GROUPS)
    all_ext = EX["F1"] + EX["F4"] + EX["F5"]
    v = [("full45", all_base),
         ("full45+all", all_base + all_ext)]
    # 向后 leave-one-group-out
    for k in GROUPS:
        v.append((f"-{k}", cols_of([g for g in GROUPS if g != k])))
    # 向前堆叠
    fwd = [("ast_shape", cols_of(["scalar"])),
           ("+libs", cols_of(["scalar", "libs"])),
           ("+ops", cols_of(["scalar", "libs", "ops"])),
           ("+scale", cols_of(["scalar", "libs", "ops", "scale"])),
           ("+inter", all_base),
           ("+extras", all_base + all_ext)]
    v += fwd
    # 定向子集（ops 为核心；测 libs/scale/inter 的必要性）
    for tag, ks in [("ops", ["ops"]),
                    ("scalar+ops", ["scalar", "ops"]),
                    ("scalar+ops+scale", ["scalar", "ops", "scale"]),
                    ("scalar+ops+inter", ["scalar", "ops", "inter"]),
                    ("ops+inter", ["ops", "inter"]),
                    ("scalar+ops+libs", ["scalar", "ops", "libs"])]:
        v.append((tag, cols_of(ks)))
    # 只加免费特征
    for e in ("F1", "F4", "F5"):
        v.append((f"only_{e}", EX[e]))
        v.append((f"scalar+libs+ops+{e}", cols_of(["scalar", "libs", "ops"]) + EX[e]))
    return v


def loo_preds(X, Y, groups, clf_factory):
    pred = np.zeros_like(Y)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        for j in range(Y.shape[1]):
            if len(set(Y[tr, j])) < 2:
                pred[te, j] = int(round(Y[tr, j].mean()))
                continue
            sc = StandardScaler().fit(X[tr])
            clf = clf_factory().fit(sc.transform(X[tr]), Y[tr, j])
            pred[te, j] = clf.predict(sc.transform(X[te]))
    return pred


def macro_f1(Y, P):
    return float(np.mean([f1_score(Y[:, j], P[:, j], zero_division=0) for j in range(Y.shape[1])]))


def boot_macro_ci(P, Y, groups, B=B, seed=SEED):
    rng = np.random.RandomState(seed)
    n = len(Y)
    fn = np.array([hash(g) for g in groups])
    _, inv = np.unique(fn, return_inverse=True)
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
    fn = np.array([hash(g) for g in groups])
    _, inv = np.unique(fn, return_inverse=True)
    by = [np.where(inv == i)[0] for i in range(inv.max() + 1)]
    d = []
    for _ in range(B):
        pick = rng.randint(len(by), size=len(by))
        s = np.concatenate([by[i] for i in pick])
        d.append(macro_f1(Y[s], Pa[s]) - macro_f1(Y[s], Pb[s]))
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3), bool(lo > 0 or hi < 0)


def run_pool(tag, rows, cache):
    names = np.array([r["name"] for r in rows])
    Y = np.column_stack([np.array([int(r["core"]) for r in rows]),
                         np.array([int(r.get("mem") or 0) for r in rows])])
    # 去掉某轴全同（无信息）的列由 macro_f1 的 zero_division 处理
    M = np.array([features.vector(cache[r["path"]], r.get("n") or 1) + extra_feats(cache[r["path"]])
                  for r in rows], float)
    variants = build_variants()
    preds = {}
    out = {}
    for cname, cf in CLFS.items():
        vs = variants if cname == PRIMARY else [(t, c) for (t, c) in variants if t in KEY]
        for vtag, cols in vs:
            preds.setdefault(cname, {})[vtag] = loo_preds(M[:, cols], Y, names, cf)
        print(f"  [{tag}] LOO done: {cname}", flush=True)
    for vtag, cols in variants:
        rec = {"dim": len(cols)}
        for cname in CLFS:
            P = preds.get(cname, {}).get(vtag)
            if P is not None:
                rec[cname] = round(macro_f1(Y, P), 3)
        # 主分类器带 CI + 配对差
        P = preds[PRIMARY][vtag]
        rec["ci95"] = boot_macro_ci(P, Y, names)
        if vtag != "full45":
            dm, dlo, dhi, sig = boot_delta_ci(P, preds[PRIMARY]["full45"], Y, names)
            rec["delta_vs_full"] = [dm, dlo, dhi]
            rec["delta_sig"] = sig
        out[vtag] = rec
    print(f"\n===== pool: {tag}  n={len(rows)} 函数={len(set(names))} "
          f"| core+ {int(Y[:,0].sum())} mem+ {int(Y[:,1].sum())} =====")
    print(f"{'变体':24} {'dim':>4} {'LR':>7} {'GBM':>7} {'RF':>7}  LR_CI95        ΔvsFull")
    for vtag, _ in variants:
        r = out[vtag]
        d = r.get("delta_vs_full")
        if d:
            ds = "*" if r.get("delta_sig") else " "
            dstr = f"{d[0]:+.3f} {ds}"
        else:
            dstr = "   (ref) "
        gbm = f"{r['GBM']:.3f}" if "GBM" in r else "   -"
        rf = f"{r['RF']:.3f}" if "RF" in r else "   -"
        print(f"{vtag:24} {r['dim']:>4} {r['LR']:>7.3f} {gbm:>7} {rf:>7}  "
              f"[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}]  {dstr}")
    return out


def main():
    rows_all = [r for r in json.load(open(os.path.join(ROOT, "dataset", "labels.json")))
                if r.get("core") is not None]
    for r in rows_all:
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
        r["path"] = src_file(p)
    rows_all = [r for r in rows_all if r["path"] and os.path.exists(r["path"])]
    cache = {}
    for r in rows_all:
        cache.setdefault(r["path"], features.digest_of(r["path"], r["entry"]))

    public = [r for r in rows_all if r["group"] in ("functionbench", "sebs", "xfbench")]
    result = {}
    result["public"] = run_pool("public", public, cache)
    result["full"] = run_pool("full", rows_all, cache)

    od = os.path.join(ROOT, "results", "eval")
    os.makedirs(od, exist_ok=True)
    op = os.path.join(od, "ablation_hpog_steps.json")
    json.dump(result, open(op, "w"), indent=1, ensure_ascii=False)
    print(f"\n写盘: {op}")


if __name__ == "__main__":
    main()
