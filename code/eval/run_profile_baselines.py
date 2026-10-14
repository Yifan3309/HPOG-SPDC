"""预测层评估 v2：**修正口径 + 两轴（core, memory）**，我们的方法 vs 基线，LOO by function。

池子：dataset/labels.json（由 dataset/build.py 构建）
方法：Majority / Lib rule / Op rule / Text BoW / GenStatic / **Ours (HPOG)**
报告：每轴 P/R/F1 + 类别平衡 + **对 Majority 的增量**（W2 要求的报告口径）

跑：python3 code/eval/run_profile_baselines.py        # 需要宿主有 numpy + scikit-learn
"""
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
ROOT = os.path.dirname(CODE)              # 本仓库根（数据集里的 path 相对它）
sys.path.insert(0, CODE)          # features.py
sys.path.insert(0, HERE)          # evaluate_priors.py
import features  # noqa: E402
import evaluate_priors as EP  # noqa: E402

# 默认读数据集制品；可用 LABELS=... 覆盖
LABELS = os.environ.get("LABELS",
                        os.path.join(CODE, "..", "dataset", "labels.json"))
RESULTS = os.path.join(CODE, "..", "results", "eval")
CORE_OPS = {"GEMM", "CONV", "EINSUM"}
MEM_LIBS = {"numpy", "scipy", "pandas", "cv2", "PIL"}
AXES = ["core", "mem"]


CLF = os.environ.get("CLF", "RF")


def make_clf(seed=0):
    """所有**学习方法**共用同一个分类器 —— 保证对比只反映特征差异。"""
    if CLF == "LR":
        return LogisticRegression(max_iter=3000)
    if CLF == "GBM":
        return GradientBoostingClassifier(random_state=seed)
    return RandomForestClassifier(n_estimators=300, random_state=seed)


def loo(X, y, groups, seed=0):
    pred = np.zeros_like(y)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        if len(set(y[tr])) < 2:
            pred[te] = int(round(y[tr].mean())); continue
        sc = StandardScaler().fit(X[tr])
        pred[te] = make_clf(seed).fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
    return pred


def loo_bow(srcs, ns, y, groups, seed=0):
    """Text BoW 的**严格 LOO**：词表在每一折的**训练集上重建**。

    原实现把词表建在全部数据上（含被留出的函数），对基线构成轻微优势。
    这个对比决定论文级结论，故改为逐折重建，消除争议。
    """
    pred = np.zeros_like(y)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        EP._VOCAB.clear()
        EP.build_vocab([srcs[i] for i in np.where(tr)[0]])
        Xtr = np.array([EP.vec_text_bow(None, ns[i], srcs[i]) for i in np.where(tr)[0]])
        Xte = np.array([EP.vec_text_bow(None, ns[i], srcs[i]) for i in np.where(te)[0]])
        if len(set(y[tr])) < 2:
            pred[te] = int(round(y[tr].mean())); continue
        sc = StandardScaler().fit(Xtr)
        pred[te] = make_clf(seed).fit(sc.transform(Xtr), y[tr]).predict(sc.transform(Xte))
    return pred


def prf(y, p):
    y, p = np.asarray(y), np.asarray(p)
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    pr = tp / (tp + fp) if (tp + fp) else 0.0
    rc = tp / (tp + fn) if (tp + fn) else 0.0
    return pr, rc, (2 * pr * rc / (pr + rc) if (pr + rc) else 0.0)


def boot_macro_ci(preds, Y, m, B=2000, seed=0, alpha=0.05):
    """配对 bootstrap（按**函数**重采样）→ macro-F1 的 95% CI。

    写作规范要求每个数字都带 n + 95% CI（`serverless_paper_workspace/05_writing_style.md` §四），
    v2 口径的 0.855 此前没有 CI，这里补上。
    """
    rng = np.random.RandomState(seed)
    n = len(Y)
    stats = []
    for _ in range(B):
        s = rng.choice(n, size=n, replace=True)
        vals = []
        for j, a in enumerate(AXES):
            y, p = Y[s, j], preds[a][m][s]
            vals.append(f1_score(y, p, zero_division=0) if len(set(y)) > 1 else 0.0)
        stats.append(float(np.mean(vals)))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(lo), 3), round(float(hi), 3), round(float(np.std(stats)), 3)


def boot_delta_ci(preds, Y, m_a, m_b, B=2000, seed=0, alpha=0.05):
    """**配对差值** CI：同一次重采样下 Δ macro-F1(a) − macro-F1(b)。

    为什么必须配对：a/b 在**同一批函数**上评估，误差高度相关。
    只看两条**边际** CI 是否重叠会**严重低估**差异显著性
    （边际 CI 重叠 ≠ 差异不显著）。同一 `idx` 重采样即天然配对。
    """
    rng = np.random.RandomState(seed)
    n = len(Y)
    d = []
    for _ in range(B):
        s = rng.choice(n, size=n, replace=True)
        va, vb = [], []
        for j, a in enumerate(AXES):
            y = Y[s, j]
            if len(set(y)) < 2:
                va.append(0.0); vb.append(0.0); continue
            va.append(f1_score(y, preds[a][m_a][s], zero_division=0))
            vb.append(f1_score(y, preds[a][m_b][s], zero_division=0))
        d.append(float(np.mean(va) - np.mean(vb)))
    d = np.array(d)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(d.mean()), 3), round(float(lo), 3), round(float(hi), 3), bool(lo > 0 or hi < 0)


def main():
    rows = json.load(open(LABELS))

    def src_file(path):
        """XFBench 的 path 是**函数目录**（adapter 收目录）→ 找到入口 .py。"""
        if os.path.isdir(path):
            py = [f for f in sorted(os.listdir(path))
                  if f.endswith(".py") and not f.startswith("__")]
            if not py:
                return None
            return os.path.join(path, py[0])
        return path

    # 丢掉 core 未知的行（t@1 过低 ⇒ 标签不可用），两轴用同一行集以保证可比
    n_all = len(rows)
    rows = [r for r in rows if r.get("core") is not None]
    if len(rows) != n_all:
        print(f"⚠️ 跳过 {n_all - len(rows)} 个 core 未知（low_signal）的函数 ⇒ 有效 {len(rows)} 个\n")
    # 数据集里存的是相对本仓库根的路径；兼容绝对路径（外部引用时）
    paths = []
    for r in rows:
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
        p = src_file(p)
        paths.append(p)
    keep = [i for i, p in enumerate(paths) if p and os.path.exists(p)]
    if len(keep) != len(rows):
        print(f"⚠️ 再跳过 {len(rows)-len(keep)} 个找不到源文件的 ⇒ 有效 {len(keep)} 个\n")
    rows = [rows[i] for i in keep]
    paths = [paths[i] for i in keep]
    srcs = [open(p, encoding="utf-8", errors="ignore").read() for p in paths]
    EP.build_vocab(srcs)

    X, Xg, Xb, lib, op, names, Ns = [], [], [], [], [], [], []
    for i, r in enumerate(rows):
        d = features.digest_of(paths[i], r["entry"])
        X.append(features.vector(d, r.get("n") or 1))
        Xg.append([np.log1p(len(srcs[i].splitlines())), d["n_ops"], d["n_loops"], d["max_loop_depth"]])
        Xb.append(EP.vec_text_bow(d, r.get("n") or 1, srcs[i]))
        ops, libs = set(d["op_types"]), set(d["libs"])
        lib.append([int(bool(ops & CORE_OPS)), int(bool(libs & MEM_LIBS))])
        op.append([int(bool(ops & CORE_OPS)), int(bool(libs & MEM_LIBS))])
        names.append(r["name"])
        Ns.append(r.get("n") or 1)
    X, Xg, Xb = np.array(X, float), np.array(Xg, float), np.array(Xb, float)
    lib, op, names = np.array(lib), np.array(op), np.array(names)
    Y = np.column_stack([np.array([r["core"] for r in rows]), np.array([r["mem"] for r in rows])])

    print(f"池子 {len(rows)} 函数｜分类器 {CLF}｜口径：cpuset multi≥1.3（core）+ rss≥128MB（mem）；LOO by function\n")
    print(f"类别平衡: " + "  ".join(
        f"{aX}={Y[:, j].sum()}/{len(Y)} ({Y[:, j].mean()*100:.0f}%)" for j, aX in enumerate(AXES)))
    print()

    rng = np.random.RandomState(0)
    preds = {a: {} for a in AXES}
    for j, aX in enumerate(AXES):
        preds[aX]["Majority"] = np.full(len(Y), int(round(Y[:, j].mean())))
        preds[aX]["Lib rule"] = lib[:, j]
        preds[aX]["Op rule"] = op[:, j]
        preds[aX]["Text BoW (LOO)"] = loo_bow(srcs, Ns, Y[:, j], names)
        preds[aX]["GenStatic (LOO)"] = loo(Xg, Y[:, j], names)
        preds[aX]["Ours (HPOG, LOO)"] = loo(X, Y[:, j], names)

    methods = list(preds[AXES[0]].keys())
    print(f"{'方法':22} " + "".join(f"{a:>8}" for a in AXES)
          + f"{'macroF1':>9}{'95% CI':>17}{'ΔvsMajority':>13}")
    out = {}
    for m in methods:
        f1s = [f1_score(Y[:, j], preds[a][m], zero_division=0) for j, a in enumerate(AXES)]
        maj = [f1_score(Y[:, j], preds[a]["Majority"], zero_division=0) for j, a in enumerate(AXES)]
        lo, hi, sd = boot_macro_ci(preds, Y, m)          # 必须先算，print 要用
        print(f"{m:22} " + "".join(f"{f:8.3f}" for f in f1s)
              + f"{np.mean(f1s):9.3f} [{lo:.3f},{hi:.3f}]"
              + f"{np.mean(f1s)-np.mean(maj):+13.3f}")
        out[m] = {"per_axis_f1": {a: round(f1s[j], 3) for j, a in enumerate(AXES)},
                  "macro_f1": round(float(np.mean(f1s)), 3),
                  "macro_f1_ci95": [lo, hi],
                  "macro_f1_boot_sd": sd,
                  "delta_vs_majority": round(float(np.mean(f1s) - float(np.mean(maj))), 3)}
    print("\n各轴明细：")
    for m in methods:
        for j, a in enumerate(AXES):
            pr, rc, f1 = prf(Y[:, j], preds[a][m])
            print(f"  {m:22} {a:5} P={pr:.3f} R={rc:.3f} F1={f1:.3f} (正类 {Y[:, j].sum()})")

    # 与 Ours 的**配对**差值 CI（判定 C1 能用多强的措辞）
    print("\n与 Ours 的配对差值（Δmacro-F1，同一重采样）:")
    for m in methods:
        if m == "Ours (HPOG, LOO)":
            continue
        dm, dlo, dhi, sig = boot_delta_ci(preds, Y, "Ours (HPOG, LOO)", m)
        out[m]["delta_vs_ours_paired"] = [dm, dlo, dhi]
        out[m]["delta_vs_ours_significant"] = sig
        print(f"  Ours − {m:20} Δ={dm:+.3f}  CI [{dlo:+.3f}, {dhi:+.3f}]  "
              f"{'**显著**' if sig else '不显著（CI 跨 0）'}")

    dst = os.environ.get("PROFILE_OUT", os.path.join(RESULTS, "profile_baselines.json"))
    os.makedirs(RESULTS, exist_ok=True)
    json.dump({"n": len(rows), "axes": AXES,
               "class_balance": {a: int(Y[:, j].sum()) for j, a in enumerate(AXES)},
               "methods": out}, open(dst, "w"),
              indent=2, ensure_ascii=False)
    print(f"\n写盘: {dst}")


if __name__ == "__main__":
    main()
