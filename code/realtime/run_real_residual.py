#!/usr/bin/env python3
"""真机残差 PPO 评估（拓展）。只写 results/ext/realtime，不碰冻结主结果。

用法：
  ./.venv-gate/bin/python code/realtime/run_real_residual.py \
      --functions fb_matmul xfb_text_encrypt --windows 4 --sessions 1 \
      --outdir results/ext/realtime --tag residual_smoke
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.join(ROOT, "code") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "code"))

from ow_policy_eval import run_real  # noqa: E402

FUNCS5 = ["fb_matmul", "fb_face_detection", "sebs_110_dynamic_html",
          "xfb_text_encrypt", "xfb_multimedia_resnet"]
POLICIES3 = ["history_correct", "probe_random_order", "spdc_residual"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--functions", nargs="*", default=FUNCS5)
    ap.add_argument("--policies", nargs="*", default=POLICIES3)
    ap.add_argument("--pattern", default="sine")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-budget", type=int, default=1)
    ap.add_argument("--probe-reps", type=int, default=1)
    ap.add_argument("--residual-model",
                    default=os.path.join(ROOT, "results", "ext", "models",
                                         "ppo_residual_s0.zip"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "ext", "realtime"))
    ap.add_argument("--tag", default="residual")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    if not os.path.exists(a.residual_model):
        raise SystemExit(f"找不到模型: {a.residual_model}；先运行 "
                         f"code/experiments/train_rl_residual_models.py")
    resume = not a.no_resume

    for fn in a.functions:
        act = "ow_c_" + fn
        fp = os.path.join(a.outdir, f"ow_{a.tag}_{fn}_{a.pattern}.json")
        prev = {}
        if resume and os.path.exists(fp):
            d0 = json.load(open(fp))
            if (d0.get("pattern") == a.pattern and d0.get("windows") == a.windows
                    and d0.get("policies") == a.policies):
                for r in d0.get("rows", []):
                    if "session" in r:
                        prev.setdefault(r["session"], []).append(r)
        all_rows = []
        for s in range(a.sessions):
            have = prev.get(s, [])
            if resume and len(have) == a.windows * len(a.policies):
                print(f"\n===== {fn} session {s} (skip: done) =====")
                all_rows += have
                continue
            print(f"\n===== {fn} session {s} =====")
            new_rows = run_real(
                fn, a.policies, a.pattern, a.windows, a.seed + s, act,
                probe_budget=a.probe_budget, probe_reps=a.probe_reps,
                residual_model=a.residual_model)
            for r in new_rows:
                r["session"] = s
            all_rows = [r for r in all_rows if r.get("session") != s] + new_rows
            json.dump({
                "function": fn, "pattern": a.pattern, "windows": a.windows,
                "seed": a.seed, "sessions": a.sessions, "policies": a.policies,
                "probe_budget": a.probe_budget, "probe_reps": a.probe_reps,
                "residual_model": a.residual_model, "tag": a.tag,
                "rows": all_rows,
            }, open(fp, "w"), indent=1, ensure_ascii=False)
        print("写盘:", fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
