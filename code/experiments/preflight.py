"""PPO 仿真前**预备检查**（readiness gate）：把开训前所有前置条件一次性核一遍。

检查项（A–E 为门禁，F 为信息）：
  A. 标定契约 profiles.json：池=REPRESENTATIVE_POOL、每函数 ≥2 ops、口径 docker-cpuset、init 实测
  B. 标定质量 results/calib/calib_quality.json：summary.fail == 0
  C. mem 轴校验 results/realtime/ow_mem_check.json：all_pass == True
  D. 环境自检：obs 维度=26、动作数=48、同 seed 可复现、服务模型单调
  E. PPO 运行依赖：稳定基线3/gymnasium/torch（当前解释器）+ gym adapter / ppo_policy 是否就绪
  F. 冒烟报告 results/smoke/smoke_report.json（信息）

产出：results/eval/preflight.json（含逐项 status: PASS/WARN/FAIL） + stdout 表；有 FAIL → exit 1。

用法：
  python3 code/experiments/preflight.py          # 或 make preflight
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(CODE, ".."))
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402

from faasenv import CONFIG, ServerlessProvisioningEnv, ServiceModel, load_profiles  # noqa: E402
from faasenv.env import OBS_DIM  # noqa: E402
from faasenv.profiles import CALIB_PATH, REPRESENTATIVE_POOL  # noqa: E402
from faasenv.service_model import FunctionProfile  # noqa: E402

OUT = os.path.join(ROOT, "results", "eval", "preflight.json")
CALIB_Q = os.path.join(ROOT, "results", "calib", "calib_quality.json")
MEM_CHK = os.path.join(ROOT, "results", "realtime", "ow_mem_check.json")
SMOKE = os.path.join(ROOT, "results", "smoke", "smoke_report.json")
# PPO 依赖在 mamba conda 环境（系统 python 无 torch/SB3）
MAMBA_PY = "/home/fan/miniconda3/envs/mamba/bin/python"


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def check_profiles(items):
    doc = _load_json(CALIB_PATH)
    if not doc:
        return items.append(("A. 标定契约", "FAIL", f"缺 {CALIB_PATH}"))
    fns = {f["name"]: f for f in doc.get("functions", [])}
    missing = set(REPRESENTATIVE_POOL) - set(fns)
    bad_ops = [n for n, f in fns.items() if len(f.get("ops", [])) < 2]
    bad_scope = [n for n, f in fns.items() if f.get("backend") != "docker-cpuset"]
    bad_init = [n for n, f in fns.items() if f.get("init_source") != "measured"]
    if missing:
        return items.append(("A. 标定契约", "FAIL", f"缺池内函数 {missing}"))
    detail = f"{len(fns)} 函数；≥2 ops ✓；docker-cpuset ✓"
    if bad_ops:
        return items.append(("A. 标定契约", "FAIL", f"<2 ops: {bad_ops}"))
    if bad_scope:
        return items.append(("A. 标定契约", "FAIL", f"口径非 docker-cpuset: {bad_scope}"))
    status = "PASS" if not bad_init else "WARN"
    items.append(("A. 标定契约", status, detail + (f"；init 非实测: {bad_init}" if bad_init else "；init 全实测 ✓")))


def check_quality(items):
    d = _load_json(CALIB_Q)
    if not d:
        return items.append(("B. 标定质量", "FAIL", f"缺 {CALIB_Q}（先跑 calib_quality.py）"))
    s = d.get("summary", {})
    fail, warn = s.get("fail"), s.get("warn")
    items.append(("B. 标定质量", "PASS" if fail == 0 else "FAIL",
                  f"fail={fail} warn={warn} mono_viol={s.get('mono_viol')}"))


def check_mem(items):
    d = _load_json(MEM_CHK)
    if not d:
        return items.append(("C. mem 轴校验", "WARN", f"缺 {MEM_CHK}（可选）"))
    ok = d.get("all_pass")
    kinds = {p["probe"]: p.get("kind") for p in d.get("probes", [])}
    conf = [k for k, v in kinds.items() if v == "confounded"]
    items.append(("C. mem 轴校验", "PASS" if ok else "FAIL",
                  f"all_pass={ok}" + (f"；confounded(BLAS)={conf}" if conf else "")))


def _run_trace(fn, pattern, seed, actions):
    sm = ServiceModel({fn.name: fn})
    env = ServerlessProvisioningEnv(fn, sm, CONFIG, seed=seed)
    obs, _ = env.reset(seed=seed, pattern=pattern)
    rewards, done, i = [], False, 0
    while not done and i < len(actions):
        obs, r, term, trunc, _ = env.step(actions[i])
        rewards.append(round(float(r), 8))
        done = term or trunc
        i += 1
    return tuple(np.round(obs, 8).tolist()), tuple(rewards)


def check_env(items):
    profiles = load_profiles()
    fns = [FunctionProfile(p) for p in profiles]
    if CONFIG.n_actions != 48 or OBS_DIM != 26:
        return items.append(("D. 环境自检", "FAIL", f"n_actions={CONFIG.n_actions} obs_dim={OBS_DIM}"))
    # 维度
    fn = fns[0]
    sm = ServiceModel({fn.name: fn})
    env = ServerlessProvisioningEnv(fn, sm, CONFIG, seed=0)
    obs, _ = env.reset(seed=0, pattern="sine")
    if obs.shape != (OBS_DIM,):
        return items.append(("D. 环境自检", "FAIL", f"obs.shape={obs.shape} != {(OBS_DIM,)}"))
    # 可复现：同 seed 两次 trace 一致
    acts = [(i * 7) % 48 for i in range(16)]
    repro_all = True
    for f in fns:
        a = _run_trace(f, "random", 0, acts)
        b = _run_trace(f, "random", 0, acts)
        repro_all &= (a == b)
    # 服务模型单调：端点 t(1)≥t(4)（xfb 的 t2/t4 有测量抖动，不强制 t2 居中）
    mono, bad = True, []
    for f in fns:
        for o in f.ops:
            t1, t4 = f.t_service_ms(1, o.n), f.t_service_ms(4, o.n)
            if t1 < t4 * 0.90:      # 允许 10% 测量抖动（单线程函数 t1≈t4）
                mono = False
                bad.append((f.name, o.op, round(t1, 1), round(t4, 1)))
    # c_eff 口径
    eff_ok = (sm.effective_cores(1, 128) == 0.25 and sm.effective_cores(4, 512) == 1.0
              and sm.effective_cores(4, 1024) == 2.0 and sm.effective_cores(2, 128) == 0.25)
    if not (repro_all and mono and eff_ok):
        return items.append(("D. 环境自检", "FAIL",
                             f"repro={repro_all} t1≥t4={mono}{bad} c_eff={eff_ok}"))
    items.append(("D. 环境自检", "PASS",
                  f"obs_dim=26 n_actions=48；{len(fns)} 函数×16步可复现；t(1)≥t(4)；c_eff 口径✓"))


def check_runtime(items):
    have = []
    for mod in ("torch", "gymnasium", "stable_baselines3"):
        try:
            __import__(mod)
            have.append(mod)
        except Exception:
            pass
    adapters = all(os.path.exists(os.path.join(CODE, p))
                   for p in ("faasenv/gym_adapter.py", "policies/ppo_policy.py"))
    interp = sys.executable
    if len(have) == 3:
        status = "PASS" if adapters else "WARN"
        detail = f"torch/gymnasium/SB3 均在 {interp}"
    else:
        status = "WARN"  # 非致命：PPO 跑在 mamba 环境
        detail = (f"当前解释器缺 {set(['torch','gymnasium','stable_baselines3'])-set(have)}；"
                  f"PPO 请用 {MAMBA_PY}")
    if not adapters:
        detail += "；gym_adapter.py/ppo_policy.py 尚未实现（gate 需先补）"
    items.append(("E. PPO 运行依赖", status, detail))


def check_smoke(items):
    d = _load_json(SMOKE)
    ok = bool(d and d.get("checks", {}).get("all_passed"))
    items.append(("F. 冒烟报告", "PASS" if ok else "WARN",
                  f"{SMOKE} all_passed={ok}" if d else f"缺 {SMOKE}（跑 make smoke）"))


def main():
    items = []
    check_profiles(items)
    check_quality(items)
    check_mem(items)
    check_env(items)
    check_runtime(items)
    check_smoke(items)

    n_fail = sum(1 for _, s, _ in items if s == "FAIL")
    print("PPO 仿真预备检查")
    for name, status, detail in items:
        print(f"  [{status:<4}] {name:<14} {detail}")
    print(f"\n结论: {'可以开训（无 FAIL）' if n_fail == 0 else f'{n_fail} 项 FAIL，暂不可开训'}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"items": [{"name": n, "status": s, "detail": d} for n, s, d in items],
               "n_fail": n_fail, "ready": n_fail == 0}, open(OUT, "w"), indent=1)
    print(f"报告: {OUT}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
