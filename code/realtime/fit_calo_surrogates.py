"""用**我们真机标定**的 CSV 拟合 CALO 的 6 个 LightGBM surrogate，补齐标定目录。

CALO 只**加载** surrogate，不带训练器；而它的配置校验要求标定目录里同时有
    warm/cold/burst_profile.csv  +  lightgbm_service/{6 个 joblib + metadata.json}

本脚本做的就是这一步：按 CALO **推理时的 payload 特征**拟合，保证口径一致
    warm  : features=[benchmark, architecture, memory_mb, timeout_sec]         target=log1p(mean/p95)
    cold  : 同上                                                              target=log1p(cold_overhead mean/p95)
    burst : 同上 + concurrency                                                target=log1p(slowdown mean/p95)

用法
    M=/home/fan/miniconda3/envs/mamba/bin/python
    $M code/realtime/fit_calo_surrogates.py --selftest
    $M code/realtime/fit_calo_surrogates.py --calib results/realtime/calibration/x64
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
WARM_F = ["benchmark", "architecture", "n", "memory_mb", "timeout_sec"]   # [M4] 加工作点 n
BURST_F = WARM_F + ["concurrency"]
TARGETS = [
    ("warm_mean_model", "warm_profile.csv", WARM_F, "mean_client_latency_ms"),
    ("warm_p95_model", "warm_profile.csv", WARM_F, "p95_latency_ms"),
    ("cold_overhead_mean_model", "cold_profile.csv", WARM_F, "estimated_cold_overhead_ms"),
    ("cold_overhead_p95_model", "cold_profile.csv", WARM_F, "estimated_p95_cold_overhead_ms"),
    ("burst_slowdown_mean_model", "burst_profile.csv", BURST_F, "latency_slowdown_mean"),
    ("burst_slowdown_p95_model", "burst_profile.csv", BURST_F, "latency_slowdown_p95"),
]


def _prep(df, feats):
    """**保持原始字符串**，编码交给 Pipeline —— 这样 CALO 传原串也能预测。

    [M4] feats 里含数值列 n（工作点）；若旧 CSV 没有 n 列则补默认 500。
    """
    for c in feats:
        if c not in df.columns:
            df[c] = 500 if c == "n" else df.get(c, 0)
    return df[feats].copy()


def _make_model():
    cats = ["benchmark", "architecture"]
    ct = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats)],
        remainder="passthrough")
    return Pipeline([("ct", ct),
                     ("lgbm", LGBMRegressor(n_estimators=200, learning_rate=0.05,
                                            num_leaves=15, min_child_samples=2,
                                            verbose=-1, random_state=42))])


def fit_one(df, feats, target):
    d = df.dropna(subset=[target]).copy()
    if len(d) < 5:
        raise ValueError(f"{target}: 有效样本只有 {len(d)} 行，太少")
    # CALO 用 expm1 反变换 ⇒ 目标必须 >= 0。
    # 但 measured 的 cold overhead / slowdown 在噪声下可能 <=0（甚至 <-1），
    # log1p 会直接给 NaN —— 这里先清 NaN/inf 再截断到 0 下限。
    vals = np.nan_to_num(d[target].astype(float).values, nan=0.0, posinf=0.0, neginf=0.0)
    vals = np.clip(vals, 0.0, None)
    x, y = _prep(d, feats), np.log1p(vals)
    cut = max(1, int(0.8 * len(x)))
    m = _make_model()
    m.fit(x.iloc[:cut], y[:cut])
    pred = m.predict(x.iloc[cut:]) if len(x) > cut else m.predict(x)
    truth = y[cut:] if len(x) > cut else y
    mae = float(np.mean(np.abs(np.expm1(pred) - np.expm1(truth))))
    rmse = float(np.sqrt(np.mean((np.expm1(pred) - np.expm1(truth)) ** 2)))
    m.fit(x, y)                                  # 最终模型用全部数据
    return m, dict(rows=len(d), mae=mae, rmse=rmse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", default=os.path.join(ROOT, "results", "realtime", "calibration", "x64"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        os.makedirs("/tmp/calo_st", exist_ok=True)
        rng = np.random.default_rng(0)
        bms = ["np_dot", "np_matmul"]; mems = [256, 512, 1024, 2048]
        rows = [dict(benchmark=b, architecture="x64", memory_mb=m, timeout_sec=60,
                     mean_client_latency_ms=100 / (m / 256) + rng.normal(0, 3),
                     p95_latency_ms=140 / (m / 256) + rng.normal(0, 4),
                     successful_invocations=10, profile_source="synthetic")
                for b in bms for m in mems]
        pd.DataFrame(rows).to_csv("/tmp/calo_st/warm_profile.csv", index=False)
        pd.DataFrame([dict(r, idle_gap_sec=0,
                           estimated_cold_overhead_ms=r["mean_client_latency_ms"] * 2,
                           estimated_p95_cold_overhead_ms=r["p95_latency_ms"] * 2)
                      for r in rows]).to_csv("/tmp/calo_st/cold_profile.csv", index=False)
        pd.DataFrame([dict(r, concurrency=c,
                           latency_slowdown_mean=1 + 0.05 * c,
                           latency_slowdown_p95=1 + 0.08 * c)
                      for r in rows for c in (1, 4, 16)]
                     ).to_csv("/tmp/calo_st/burst_profile.csv", index=False)
        a.calib = "/tmp/calo_st"

    if not os.path.isdir(a.calib):
        print(f"标定目录不存在：{a.calib}"); return 1
    out = os.path.join(a.calib, "lightgbm_service")
    os.makedirs(out, exist_ok=True)
    print(f"标定目录: {a.calib}\n输出: {out}\n")
    meta = dict(schema_version=1, architecture="x64", format="joblib", library="lightgbm",
                serialization_environment={"scikit_learn": __import__("sklearn").__version__},
                test_size=0.2, random_state=42, models={})
    for name, src, feats, target in TARGETS:
        p = os.path.join(a.calib, src)
        if not os.path.exists(p):
            print(f"  [skip] 缺 {src}"); continue
        df = pd.read_csv(p)
        if target not in df.columns or df[target].isna().all():
            print(f"  [skip] {src} 没有有效列 {target}"); continue
        m, stats = fit_one(df, feats, target)
        joblib.dump(m, os.path.join(out, f"{name}.joblib"))
        meta["models"][name] = dict(file=f"{name}.joblib", **stats)
        print(f"  [ok] {name:28s} rows={stats['rows']:4d} mae={stats['mae']:.1f} rmse={stats['rmse']:.1f}")
    json.dump(meta, open(os.path.join(out, "metadata.json"), "w"), indent=1)
    print(f"\n写盘 {out}/（{len(meta['models'])} 个模型 + metadata.json）")

    # 自检：用 CALO 自己的加载器读回来
    sys.path.insert(0, os.path.expanduser("~/serverless/corpora/calo"))
    try:
        from rl_optimizer.lightgbm_service_surrogate import LightGBMServiceSurrogate
        s = LightGBMServiceSurrogate(out)
        print("CALO 加载器 is_ready =", s.is_ready)
        w = s.predict_warm(meta['models'] and list(pd.read_csv(os.path.join(a.calib, 'warm_profile.csv')).benchmark)[0], 512, 60, "x64")
        print("predict_warm(…,512,60,x64) =", w)
    except Exception as e:
        print(f"[warn] 用 CALO 加载器自检失败（不影响写盘）：{e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
