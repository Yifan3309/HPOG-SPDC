"""HPOG 特征消融：45 维向量里**到底哪部分在起作用**。

不预设结论 —— 把向量按语义切块，逐块与组合做 LOO，看增量来自哪里：

    scalar(3)   n_ops / n_loops / max_loop_depth
    ops(16)     算子类计数（GEMM/CONV/SORT/...）—— "算子类语义"本体
    libs(14)    库计数（numpy/cv2/igraph/...）
    scale(5)    log_n / parallel×log_n / n_size_known / 工作量对数
    inter(6)    算子×规模、循环×规模交互

用法：python3 code/eval/ablate_hpog.py [--labels dataset/labels.json]
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import features                                     # noqa: E402

OPS, LIBS = features.OPS, features.LIBS
# 向量布局（见 features.vector）
SL = {
    "scalar":  (0, 3),
    "ops":     (3, 3 + len(OPS)),
    "libs":    (3 + len(OPS), 3 + len(OPS) + len(LIBS)),
    "scale":   (3 + len(OPS) + len(LIBS), 3 + len(OPS) + len(LIBS) + 5),
    "inter":   (3 + len(OPS) + len(LIBS) + 5, None),
}
CLFS = {
    "RF":  lambda: RandomForestClassifier(n_estimators=300, random_state=0),
    "GBM": lambda: GradientBoostingClassifier(random_state=0),
    "LR":  lambda: LogisticRegression(max_iter=2000),
}


def loo(X, y, groups, clf_factory):
    pred = np.zeros_like(y)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        if len(set(y[tr])) < 2:
            pred[te] = int(round(y[tr].mean())); continue
        sc = StandardScaler().fit(X[tr])
        pred[te] = clf_factory().fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(ROOT, "dataset", "labels.json"))
    a = ap.parse_args()

    rows = [r for r in json.load(open(a.labels)) if r.get("core") is not None]
    paths = []
    for r in rows:
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
        if os.path.isdir(p):
            py = [f for f in sorted(os.listdir(p)) if f.endswith(".py") and not f.startswith("__")]
            p = os.path.join(p, py[0]) if py else None
        paths.append(p)
    keep = [i for i, p in enumerate(paths) if p and os.path.exists(p)]
    rows = [rows[i] for i in keep]; paths = [paths[i] for i in keep]

    X, names = [], []
    for i, r in enumerate(rows):
        d = features.digest_of(paths[i], r["entry"])
        X.append(features.vector(d, r.get("n") or 1))
        names.append(r["name"])
    X = np.array(X, float)
    names = np.array(names)
    Y = np.array([r["core"] for r in rows])
    print(f"池子 {len(rows)}｜core+ {Y.sum()}/{len(Y)}｜向量 {X.shape[1]} 维\n")

    SUBSETS = [("全向量", None)] + [(k, SL[k]) for k in SL] + [
        ("scalar+ops", None), ("ops+inter", None), ("libs+scale", None),
    ]
    def pick(sub):
        if sub is None: return X
        lo, hi = sub
        return X[:, lo:hi] if hi else X[:, lo:]
    MANUAL = {
        "scalar+ops": ["scalar", "ops"],
        "ops+inter": ["ops", "inter"],
        "libs+scale": ["libs", "scale"],
    }
    print(f"{'特征子集':16} {'维度':>4}  " + "  ".join(f"{c:>7}" for c in CLFS))
    results = {}
    for name, sub in SUBSETS:
        if name in MANUAL:
            cols = []
            for k in MANUAL[name]:
                lo, hi = SL[k]; cols += list(range(lo, hi if hi else X.shape[1]))
            Xi = X[:, cols]
        else:
            Xi = pick(sub)
        fs = []
        for cname, cf in CLFS.items():
            f1 = f1_score(Y, loo(Xi, Y, names, cf), zero_division=0)
            fs.append(f1); results[(name, cname)] = round(f1, 3)
        print(f"{name:16} {Xi.shape[1]:>4}  " + "  ".join(f"{v:7.3f}" for v in fs))

    od = os.path.join(ROOT, "results", "eval")
    if os.path.isdir(od):
        flat = {f"{a}|{b}": v for (a, b), v in results.items()}
        json.dump(flat, open(os.path.join(od, "ablation_hpog.json"), "w"),
                  indent=2, ensure_ascii=False)
    print("\n注：只报 F1，未做配对检验 —— 这块是**探索**，不是结论。")


if __name__ == "__main__":
    main()
