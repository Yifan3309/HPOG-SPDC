"""冒烟测试（ENV_SPEC §7）：只验跑通，不判胜负。

通过标准：
  1. 3 函数 × 4 pattern × seed{0,1,2}：reset/step 全程无异常
  2. 每步指标齐全且 reward 有限
  3. 同 seed 逐字节可复现
  4. 产出 results/smoke/smoke_report.json（含 env 指纹）

跑：python3 code/experiments/run_smoke.py   或   make smoke
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(CODE, ".."))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402

from faasenv import (  # noqa: E402
    CONFIG,
    ServerlessProvisioningEnv,
    ServiceModel,
    load_profiles,
)
from faasenv.service_model import FunctionProfile  # noqa: E402
from faasenv.profiles import build_profiles_if_missing, load_profiles  # noqa: E402
from policies import GreedyPolicy, RandomPolicy, StaticPolicy  # noqa: E402

SEEDS = [0, 1, 2]
N_FUNCTIONS = 3
OUT = os.path.join(ROOT, "results", "smoke", "smoke_report.json")


def env_fingerprint() -> dict:
    from faasenv.profiles import CALIB_PATH
    h = hashlib.sha256()
    for p in [
        os.path.join(ROOT, "code", "faasenv", "env.py"),
        os.path.join(ROOT, "code", "faasenv", "service_model.py"),
        os.path.join(ROOT, "code", "faasenv", "instance.py"),
        os.path.join(ROOT, "code", "faasenv", "action_space.py"),
        os.path.join(ROOT, "code", "faasenv", "workloads.py"),
        CALIB_PATH,
    ]:
        if os.path.exists(p):
            h.update(p.encode())
            with open(p, "rb") as f:
                h.update(f.read())
    return {"sha256_16": h.hexdigest()[:16]}


def run_one(fn_prof, pattern, seed, policy_name):
    sm = ServiceModel({fn_prof.name: fn_prof})
    env = ServerlessProvisioningEnv(fn_prof, sm, CONFIG, seed=seed)
    obs, meta = env.reset(seed=seed, pattern=pattern)
    if policy_name == "random":
        pol = RandomPolicy(env.n_actions, seed=seed)
    elif policy_name == "greedy":
        pol = GreedyPolicy(env)
    else:
        pol = StaticPolicy(env.space.get_action_id(1, 128, 60))
    trace, total_r = [], 0.0
    done = False
    while not done:
        a = pol.act(obs, env.peek())
        obs, r, term, trunc, info = env.step(a)
        assert np.isfinite(r), f"reward 非有限: {r}"
        for k in ("mean_latency_ms", "p95_latency_ms", "success_rate",
                  "cold_rate", "cost_usd", "n", "lam"):
            assert k in info, f"缺指标 {k}"
        total_r += r
        trace.append(info)
        done = term or trunc
    return {
        "steps": len(trace),
        "total_reward": round(total_r, 6),
        "mean_latency_ms": round(float(np.mean([x["mean_latency_ms"] for x in trace])), 3),
        "mean_success_rate": round(float(np.mean([x["success_rate"] for x in trace])), 4),
        "mean_cold_rate": round(float(np.mean([x["cold_rate"] for x in trace])), 4),
        "total_cost_usd": round(sum(x["cost_usd"] for x in trace), 8),
        "config_trace_hash": hashlib.sha256(
            json.dumps([x["action"] for x in trace]).encode()).hexdigest()[:16],
        "reward_trace_hash": hashlib.sha256(
            json.dumps([round(x["reward"], 6) for x in trace]).encode()).hexdigest()[:16],
    }


def main():
    profiles = load_profiles()
    assert len(profiles) >= N_FUNCTIONS, f"标定契约函数不足: {len(profiles)}"
    fns = [FunctionProfile(p) for p in profiles[:N_FUNCTIONS]]
    patterns = ["sine", "spike", "decay", "random"]

    report = {"fingerprint": env_fingerprint(), "runs": {}, "checks": {}}
    ok_all = True
    for fn in fns:
        for pattern in patterns:
            runs, reruns = {}, {}
            for seed in SEEDS:
                for pol in ("random", "static_min", "greedy"):
                    runs[f"s{seed}_{pol}"] = run_one(fn, pattern, seed, pol)
                    reruns[f"s{seed}_{pol}"] = run_one(fn, pattern, seed, pol)
            key = f"{fn.name}|{pattern}"
            # 复现性：同配置重跑一次，trace hash 逐字节一致
            repro = all(
                reruns[k]["config_trace_hash"] == v["config_trace_hash"]
                and reruns[k]["reward_trace_hash"] == v["reward_trace_hash"]
                for k, v in runs.items()
            )
            ok = repro
            ok_all &= ok
            report["runs"][key] = runs
            report["checks"][key] = {"reproducible": repro}

    report["checks"]["all_passed"] = bool(ok_all)
    report["smoke_standard"] = "仅跑通不判胜负（ENV_SPEC §7）"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    n_ok = sum(1 for k, v in report["checks"].items() if k != "all_passed" and v["reproducible"])
    print(f"冒烟: {n_ok}/{len(report['runs'])} 通过 | all_passed={ok_all}")
    print(f"报告: {OUT}")
    for k, v in list(report["runs"].items())[:2]:
        r = v["s0_greedy"]
        print(f"  示例 {k}: steps={r['steps']} R={r['total_reward']} "
              f"lat={r['mean_latency_ms']}ms succ={r['mean_success_rate']}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
