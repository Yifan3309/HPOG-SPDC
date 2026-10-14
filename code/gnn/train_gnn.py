"""L3：用纯 torch 的小 GNN 学 HPOG 图的表示，预测"能否吃多核"。

与手工特征基线（L2，acc≈0.903）**同任务、同协议（留一函数法）**对比。
在 mamba 环境跑（有 torch）：
  python system/gnn/train_gnn.py
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)
import features  # noqa: E402
import hpog_torch  # noqa: E402

# 自包含：直接读本仓库的数据集制品（可换 LABELS 指向子集，如只公开层）
LABELS = os.environ.get("LABELS", os.path.join(ROOT, "dataset", "labels.json"))


def load_samples():
    out = []
    for r in json.load(open(LABELS)):
        if r.get("core") is None:            # low_signal → core 未知，不进分类
            continue
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(ROOT, r["path"])
        if os.path.isdir(p):                 # XFBench 存的是目录
            py = [f for f in sorted(os.listdir(p)) if f.endswith(".py") and not f.startswith("__")]
            if not py:
                continue
            p = os.path.join(p, py[0])
        out.append((r["name"], p, r["entry"], r.get("n") or 1, r["multi"]))
    return out

THRESH = 1.3
EPOCHS = 300
HID = 32


class GNN(nn.Module):
    def __init__(self, in_dim, hid=HID):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hid)
        self.l2 = nn.Linear(hid, hid)
        self.head = nn.Linear(hid + 1, 1)     # +1 = log10(n)

    def forward(self, x, edge_index, gfeat):
        h = torch.relu(self.l1(x))
        src, dst = edge_index
        agg = torch.zeros_like(h)
        if src.numel():
            agg.index_add_(0, dst, h[src])
            deg = torch.zeros(h.size(0))
            deg.index_add_(0, dst, torch.ones(src.size(0)))
            agg = agg / deg.clamp(min=1).unsqueeze(1)
        h = torch.relu(self.l2(h + agg))
        g = h.mean(0)                              # 图池化
        return self.head(torch.cat([g, gfeat])).squeeze(-1)


def load():
    rows = load_samples()
    cache = {}
    items = []
    for name, path, entry, n, multi in rows:
        if path not in cache:
            cache[path] = hpog_torch.graph_for(path, entry)
        x, ei, gf = hpog_torch.to_tensors(cache[path], n)
        items.append({"name": name, "x": x, "ei": ei, "gf": gf,
                      "y": float(multi >= THRESH), "n": n, "path": path, "entry": entry})
    return items


def train_eval(train_items, test_items, seed=0):
    torch.manual_seed(seed)
    model = GNN(hpog_torch.NDIM)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    ys = torch.tensor([it["y"] for it in train_items])
    pos_w = (len(ys) - ys.sum()) / ys.sum().clamp(min=1)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for _ in range(EPOCHS):
        model.train()
        opt.zero_grad()
        losses = [lossf(model(it["x"], it["ei"], it["gf"]).unsqueeze(0),
                        torch.tensor([it["y"]])) for it in train_items]
        loss = torch.stack(losses).mean()
        loss.backward()
        opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for it in test_items:
            preds.append(int(torch.sigmoid(model(it["x"], it["ei"], it["gf"])) >= 0.5))
    return preds


def handcrafted_loo(items):
    """L2 手工特征基线（同协议），用于直接对照。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    groups = np.array([it["name"] for it in items])
    ys = np.array([it["y"] for it in items])
    X = np.array([features.vector(features.digest_of(it["path"], it["entry"]), it["n"])
                  for it in items], float)
    pred = np.zeros_like(ys)
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), ys[tr])
        pred[te] = clf.predict(sc.transform(X[te]))
    return pred


def main():
    items = load()
    groups = sorted({it["name"] for it in items})
    print(f"样本 {len(items)}  函数 {len(groups)}  节点特征 {hpog_torch.NDIM} 维\n")
    print("留一函数法（LOO by function）...")
    gnn_pred = []
    for gi, g in enumerate(groups):
        tr = [it for it in items if it["name"] != g]
        te = [it for it in items if it["name"] == g]
        gnn_pred.extend(train_eval(tr, te, seed=gi))
    y = np.array([it["y"] for it in items])
    gnn_pred = np.array(gnn_pred)
    hc = handcrafted_loo(items)
    names = np.array([it["name"] for it in items])
    maj = np.zeros_like(y)                       # 多数类 = 恒定判"不缩放"
    print(f"  Majority      acc = {(maj == y).mean():.3f}")
    print(f"  L2 hand-craft acc = {(hc == y).mean():.3f}   (相对多数类 {(hc == y).mean()-(maj == y).mean():+.3f})")
    print(f"  L3 GNN        acc = {(gnn_pred == y).mean():.3f}   (相对多数类 {(gnn_pred == y).mean()-(maj == y).mean():+.3f})")

    # ---- 配对 bootstrap：GNN vs 手工特征（同一重采样，按函数）----
    rng = np.random.RandomState(0)
    n = len(y)
    d = []
    for _ in range(2000):
        idx = rng.choice(n, n, replace=True)
        d.append((gnn_pred[idx] == y[idx]).mean() - (hc[idx] == y[idx]).mean())
    d = np.array(d)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"\n配对差值 (GNN − 手工特征) = {d.mean():+.3f}  95%CI [{lo:+.3f}, {hi:+.3f}]"
          f"  {'**显著**' if lo > 0 or hi < 0 else '不显著'}")

    out = os.environ.get("GNN_OUT", os.path.join(ROOT, "results", "eval", "gnn_public.json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"n": n, "pos": int(y.sum()),
               "acc": {"majority": float((maj == y).mean()),
                       "handcraft": float((hc == y).mean()),
                       "gnn": float((gnn_pred == y).mean())},
               "paired_gnn_minus_handcraft": {"mean": float(d.mean()),
                                              "ci95": [float(lo), float(hi)]},
               "per_function": [{"name": str(names[i]), "y": int(y[i]),
                                 "handcraft": int(hc[i]), "gnn": int(gnn_pred[i])}
                                for i in range(n)]},
              open(out, "w"), indent=1, ensure_ascii=False)
    print(f"写盘: {out}")
    print(f"\n判据：L3 > L2 才保留 GNN。")


if __name__ == "__main__":
    main()
