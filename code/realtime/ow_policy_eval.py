#!/usr/bin/env python3
"""真机决策验证（目标 C）：在 OpenWhisk 上对同一 workload 比较供给策略。

口径（RESEARCH_DIRECTION §2 + ENV_SPEC）：
  - 真机**只动作 mem×timeout**（OW 给容器的是 --cpu-shares，core 不可直接设）；
    CPU 份额由 mem 派生：c_eff = min(4, mem/512)，与仿真 `service_model` 一致。
  - 负载/工作点轨迹复用 `faasenv/workloads.py` 的 pattern 语义与 n 档映射。
  - reward 与仿真同公式（含 availability 项），便于 sim↔real 对照。

策略（在真机 16 档空间上）：
  provider_default / random / greedy(解析) / genie_fixed(离线最优固定配置)

用法：
  python3 code/realtime/ow_policy_eval.py --selftest          # 不碰 OpenWhisk
  python3 code/realtime/ow_policy_eval.py --function fb_matmul --policies provider_default greedy --windows 8
"""
import argparse
import base64
import json
import math
import os
import random
import statistics as st
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as Ck
from sklearn.gaussian_process.kernels import Matern

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.path.insert(0, HERE)

from faasenv.profiles import load_profiles                     # noqa: E402
from faasenv.service_model import FunctionProfile, ServiceModel  # noqa: E402
from faasenv.static_prior import StaticPrior                    # noqa: E402
from faasenv.workloads import PATTERNS                          # noqa: E402
from faasenv.env import (REWARD_WEIGHTS, N_STEPS, WINDOW_S,      # noqa: E402
                         ServerlessProvisioningEnv)
from faasenv.action_space import CONFIG                           # noqa: E402

OUTDIR = os.path.join(ROOT, "results", "realtime")
REAL_MEMS = [128, 256, 512, 1024]
REAL_TIMEOUTS = [60, 120, 300, 900]
REAL_ACTIONS = [(m, t) for m in REAL_MEMS for t in REAL_TIMEOUTS]   # 16 档
KIND = "python:3.11"

# 函数注册表（name -> deploy 规格）
import ow_actions  # noqa: E402


def _fb(path, entry):
    return {"path": os.path.join(ROOT, path), "entry": entry,
            "event": lambda n: {"n": int(n), "metadata": {}}}


def _probe(name):
    return {"path": os.path.join(ROOT, "probes", f"{name}.py"), "entry": "main",
            "event": lambda n: {"n": int(n)}}


def _sample_event(fn_dir, buckets):
    """n → xfbench sample bucket（small/medium/large），返回该样本的 body。"""
    data = {}
    for b, n in buckets.items():
        p = os.path.join(fn_dir, "samples", b, "input", "input.json")
        with open(p) as f:
            data[n] = json.load(f)
    ns = sorted(data)

    def ev(n):
        b = min(ns, key=lambda x: abs(math.log(max(float(n), 1.0)) - math.log(x)))
        return data[b]
    return ev


def _face_event(n):
    return {"input_bucket": "in", "object_key": "face_sample.avi",
            "output_bucket": "out",
            "model_object_key": "haarcascade_frontalface_default.xml",
            "model_bucket": "in", "endpoint_url": "http://local",
            "aws_access_key_id": "x", "aws_secret_access_key": "y",
            "metadata": {}}


_XFB_BUCKETS = {"small": 64, "medium": 512, "large": 4096}

FUNCS = {
    "fb_matmul": _fb("corpora/functionbench/openwhisk/cpu-memory/matmul/function.py", "main"),
    "fb_face_detection": {
        "path": ow_actions.build("fb_face_detection"), "event": _face_event},
    "sebs_110_dynamic_html": {
        "path": ow_actions.build("sebs_110_dynamic_html"),
        "event": lambda n: {"username": "bench", "random_len": int(n)}},
    "xfb_text_encrypt": {
        "path": ow_actions.build("xfb_text_encrypt"),
        "event": _sample_event(ow_actions.ENCRYPT, _XFB_BUCKETS),
        "n_lo": 64, "n_hi": 512},
    "xfb_multimedia_resnet": {
        "path": ow_actions.build("xfb_multimedia_resnet"),
        "event": _sample_event(ow_actions.RESNET, _XFB_BUCKETS)},
}
for _p in ("np_matmul", "np_einsum", "np_dot", "py_loop", "py_sort"):
    FUNCS[_p] = _probe(_p)


# ---------------- OpenWhisk HTTP 客户端 ----------------
def wskprops():
    d = {}
    p = os.path.expanduser("~/.wskprops")
    if os.path.exists(p):
        for line in open(p):
            if "=" in line:
                k, v = line.strip().split("=", 1)
                d[k.strip()] = v.strip()
    return d


def invoke(name, params, timeout_s=600, retries=3):
    """阻塞调用 → (client_ms, duration_ms|None, cold|None, ok)。HTTP API（非 wsk CLI）。

    对 429/限流/瞬时错误退避重试。
    """
    pr = wskprops()
    host, auth = pr.get("APIHOST"), pr.get("AUTH")
    url = f"{host}/api/v1/namespaces/_/actions/{name}?blocking=true&result=false"
    req = urllib.request.Request(url, data=json.dumps(params).encode(), method="POST")
    req.add_header("Authorization", "Basic " + base64.b64encode(auth.encode()).decode())
    req.add_header("Content-Type", "application/json")
    for i in range(retries):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                body = json.loads(r.read().decode())
            wall = (time.perf_counter() - t0) * 1000.0
            cold = any(a.get("key") == "initTime" for a in (body.get("annotations") or []))
            dur = body.get("duration")
            return wall, (float(dur) if isinstance(dur, (int, float)) else None), cold, True
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (429, 503) and i < retries - 1:
                time.sleep(2 + 2 * i)
                continue
            return (time.perf_counter() - t0) * 1000.0, None, None, False
    return 0.0, None, None, False


def wsk(args, timeout=180):
    import subprocess
    p = subprocess.run(["wsk"] + args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def deploy(name, spec, mem, timeout_s):
    # 注意：wsk --timeout 单位是**毫秒**；env 动作空间里 timeout 是**秒**。
    last = ""
    for attempt in range(3):
        rc, out, err = wsk(["action", "update", name, spec["path"], "--kind", KIND,
                            "--memory", str(mem), "--timeout", str(int(timeout_s * 1000))],
                           timeout=180)
        if rc == 0:
            return
        last = err or out
        time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"deploy {name}@{mem}/{timeout_s}s 失败: {last}")


# ---------------- workload（对齐 workloads.py）----------------
class RealWorkload:
    def __init__(self, kind, n_lo, n_hi, n_levels=3, lambda_base=0.5, lambda_peak=4.0, seed=0):
        import numpy as np
        self.np = np
        self.kind = kind
        self.n_lo, self.n_hi, self.n_levels = n_lo, n_hi, n_levels
        self.lambda_base, self.lambda_peak = lambda_base, lambda_peak
        self.rng = np.random.default_rng(seed)
        # 复用 workloads 的乘子语义
        from faasenv.workloads import WorkloadPattern
        self.wp = WorkloadPattern(kind, N_STEPS, WINDOW_S, lambda_base, lambda_peak,
                                  n_levels, rng=self.rng)

    def window(self, t):
        lam = self.wp.arrival_rate(t)
        level = int(self.wp.n_level(t))
        w = level / max(self.n_levels - 1, 1)
        n = math.exp(math.log(self.n_lo) + w * (math.log(self.n_hi) - math.log(self.n_lo)))
        arrivals = int(self.rng.poisson(max(lam, 0.1) * WINDOW_S))
        return lam, n, min(arrivals, 64)


# ---------------- 策略（16 档真机空间）----------------
def eff_cores(mem):
    from faasenv.service_model import MEM_SHARE_MB_PER_CORE, MEM_SHARE_MIN
    return min(4.0, max(mem / MEM_SHARE_MB_PER_CORE, MEM_SHARE_MIN))


class Policies:
    def __init__(self, fp, sm, prior=None):
        self.fp, self.sm, self.prior = fp, sm, prior

    def provider_default(self, n, lam, hist):
        return (256, 60)

    def prior_only(self, n, lam, hist):
        p = self.prior.predict(self.fp.name, n)
        core, mem, to = p.config()
        return _bucket_mem(mem), _bucket_to(to)

    def random(self, n, lam, hist):
        return random.choice(REAL_ACTIONS)

    def greedy(self, n, lam, hist):
        best, bs = None, -1e18
        for (mem, to) in REAL_ACTIONS:
            ce = eff_cores(mem)
            cfg_core = 4
            svc = self.sm.service_ms(self.fp, type("C", (), {"core": cfg_core, "mem_mb": mem,
                                                             "timeout_s": to})(), n)
            rho = lam * (svc / 1000.0) / max(ce, 0.25)
            wait = svc * rho / max(1 - min(rho, 0.95), 0.05) if rho < 1 else 1e5
            lat = svc + wait
            rss = self.sm.rss_mb(self.fp, n)
            if rss > mem and rss > 0:
                reward = REWARD_WEIGHTS["availability"] * 0.0
            else:
                ok = lat <= to * 1000.0
                billed = min(lat, to * 1000.0)
                cost = self.sm.cost_usd(type("C", (), {"mem_mb": mem, "timeout_s": to})(), billed)
                lsc = 1 - min(billed / 3000, 1)
                csc = 1 - min(cost / 1e-4, 1)
                reward = (REWARD_WEIGHTS["latency"] * lsc + REWARD_WEIGHTS["cost"] * csc
                          + REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))
            if reward > bs:
                best, bs = (mem, to), reward
        return best

    def genie_fixed(self, n, lam, hist):
        """每个 (函数,n档) 的离线最优固定配置（用解析模型，0 探测）。"""
        key = round(math.log(max(n, 1)))
        if not hasattr(self, "_genie"):
            self._genie = {}
        if key not in self._genie:
            best, bs = None, -1e18
            for (mem, to) in REAL_ACTIONS:
                ce = eff_cores(mem)
                svc = self.sm.service_ms(self.fp, type("C", (), {"core": 4, "mem_mb": mem,
                                                                 "timeout_s": to})(), n)
                rss = self.sm.rss_mb(self.fp, n)
                ok = (rss <= mem or rss <= 0)
                billed = min(svc, to * 1000.0)
                cost = self.sm.cost_usd(type("C", (), {"mem_mb": mem, "timeout_s": to})(), billed)
                sc = (REWARD_WEIGHTS["latency"] * (1 - min(billed / 3000, 1))
                      + REWARD_WEIGHTS["cost"] * (1 - min(cost / 1e-4, 1))
                      + REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))
                if sc > bs:
                    best, bs = (mem, to), sc
            self._genie[key] = best
        return self._genie[key]


def _bucket_mem(x):
    return min(REAL_MEMS, key=lambda m: abs(m - x))


def _bucket_to(x):
    return min(REAL_TIMEOUTS, key=lambda t: abs(t - x))


class RealSPDC:
    """SPDC 在真机 16 档（mem×timeout）上的实现。

    先验给画像；`ρ_env/ρ_cfg` 用真机观测修正；不确定/漂移时 deploy+invoke 探测。
    `budget=0` → history_correct；`budget>0` → correct_probe。
    """

    def __init__(self, fp, sm, prior, act_name, spec, budget=2, probe_reps=1, order="prior",
                 lat_ref=3000.0, force_probe_every=0):
        self.fp, self.sm, self.prior = fp, sm, prior
        self.act_name, self.spec = act_name, spec
        self.budget, self.probe_reps, self.order = int(budget), int(probe_reps), order
        self.lat_ref = float(lat_ref)
        self.force_probe_every = int(force_probe_every)
        self.window_idx = 0
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.last = None
        self.probe_invocations = 0
        self.probe_wall_s = 0.0
        self.deploy_count = 0
        self._rng = random.Random(0)

    def _base_lat(self, mem, to, n, lam, p):
        ce = eff_cores(mem)
        svc = self.sm.service_ms(self.fp, type("C", (), {"core": 4, "mem_mb": mem,
                                                         "timeout_s": to})(), n)
        rho = lam * (svc / 1000.0) / max(ce, 0.25)
        wait = svc * rho / max(1 - min(rho, 0.95), 0.05) if rho < 1 else 1e5
        return svc + wait

    def _score(self, mem, to, n, lam, p):
        lat = self._base_lat(mem, to, n, lam, p) * math.exp(self.rho_env + self.rho_cfg.get((mem, to), 0.0))
        rss = p.rss_mb * math.exp(self.rho_rss) * math.exp(2.0 * p.std.get("log_rss", 0.5))
        if rss > mem:
            return -1e3 - (rss - mem) / max(mem, 1)
        lat_ucb = lat * math.exp(1.5 * p.std.get("log_t1", 0.5))
        ok = lat_ucb <= to * 1000.0
        billed = min(lat, to * 1000.0)
        cost = self.sm.cost_usd(type("C", (), {"mem_mb": mem, "timeout_s": to})(), billed)
        return (REWARD_WEIGHTS["latency"] * (1 - min(billed / 3000.0, 1))
                + REWARD_WEIGHTS["cost"] * (1 - min(cost / 1e-4, 1))
                + REWARD_WEIGHTS["sla"] * (1.0 if (lat < 500 and ok) else 0.0)
                + REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))

    def _absorb(self, obs_lat, succ):
        if self.last is None:
            return
        # 真机整窗失败（OOM/超时）时没有成功延迟；仍要更新 rss/失败信号，
        # 否则策略会卡在低 mem。partial failure 走下面的正常路径。
        if obs_lat is None or obs_lat <= 0:
            if succ is not None and succ < 0.5:
                self.rho_rss = min(1.5, self.rho_rss + 0.3)
                self.last_succ = float(succ)
            return
        (mem, to), n, lam, base = self.last
        resid = math.log(max(obs_lat, 1e-3) / max(base, 1e-3))
        self.n_env += 1
        self.rho_env = max(-1.5, min(1.5, self.rho_env + (resid - self.rho_env) / self.n_env))
        key = (mem, to)
        self.rho_cfg[key] = max(-1.5, min(1.5, 0.7 * self.rho_cfg.get(key, 0.0)
                                          + 0.3 * (resid - self.rho_env)))
        self.n_obs[key] = self.n_obs.get(key, 0) + 1
        if succ is not None and succ < 0.5:
            self.rho_rss = min(1.5, self.rho_rss + 0.3)

    def _triggered(self, succ):
        return succ is not None and succ < 0.5

    def choose(self, n, lam, hist, probe_fn=None, mem_cap=None):
        succ = hist.get("succ") if hist else None
        self._absorb(hist.get("lat") if hist else None, succ)
        p = self.prior.predict(self.fp.name, n)
        actions = [a for a in REAL_ACTIONS if mem_cap is None or a[0] <= mem_cap]
        scores = [self._score(m, t, n, lam, p) for (m, t) in actions]
        order = list(range(len(actions)))
        if self.order == "random":
            self._rng.shuffle(order)
        else:
            order.sort(key=lambda i: scores[i], reverse=True)
        chosen = order[0]
        trigger = (self._triggered(succ) or (self.order == "random")
                   or (self.force_probe_every > 0 and self.window_idx % self.force_probe_every == 0))
        self.window_idx += 1
        if self.budget > 0 and probe_fn is not None and trigger:
            unmeasured = [i for i in order if self.n_obs.get(actions[i], 0) == 0]
            cand = (unmeasured or order)[:self.budget]
            best, best_r = cand[0], -1e18
            for i in cand:
                mem, to = actions[i]
                lat, s, wall = probe_fn(mem, to, n)
                self.probe_invocations += self.probe_reps
                self.probe_wall_s += wall
                if lat is None:
                    r = -1e6
                else:
                    r = reward_of([lat * self.probe_reps], 0.0, self.probe_reps,
                                  int(round((1 - (s or 0)) * self.probe_reps)), 0,
                                  lat_ref=self.lat_ref)
                if r > best_r:
                    best, best_r = i, r
            if best_r > scores[chosen] + 0.02:
                chosen = best
        mem, to = actions[chosen]
        self.last = ((mem, to), n, lam, self._base_lat(mem, to, n, lam, p))
        return mem, to



class RealResidualPolicy:
    """把 sim 训练的残差 PPO 放到真机 16 档空间执行。

    与 RealSPDC 的关系：a0（不探测）与 history_correct 同一 `_score` / `_absorb`；
    PPO 只决定是否 probe_up / probe_down / probe_prior。探测判定用 3000ms 口径
    （训练口径），窗级评估仍用函数相对 lat_ref。
    """

    def __init__(self, fp, sm, prior, model_path, lat_ref=3000.0,
                 probe_reps=1, n_steps=64):
        import torch
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        self.model = PPO.load(model_path, device="cpu")
        self.fp, self.sm, self.prior = fp, sm, prior
        self.lat_ref = float(lat_ref)
        self.probe_reps = int(probe_reps)
        self.n_steps = int(n_steps)
        self.builder = ServerlessProvisioningEnv(fp, sm, CONFIG, n_steps=self.n_steps)
        self.builder._lam_hist = [0.0, 0.0]
        self.builder._hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0,
                              "cold": 0.0, "var": 0.0}
        self.builder._last_action = None
        self.rho_env = 0.0
        self.rho_rss = 0.0
        self.rho_cfg = {}
        self.n_obs = {}
        self.n_env = 0
        self.last = None
        self.last_succ = 1.0
        self.last_lat = None
        self.last_base = None
        self.window_idx = 0
        self.probe_invocations = 0
        self.probe_wall_s = 0.0
        self.deploy_count = 0
        self._prev_n = None
        self._prev_lam = None
        self._prev_p = None
        self._last_chosen = None
        self._last_chosen_sim = None
        self._lam_hist = [0.0, 0.0]
        self.last_action_taken = None
        self.last_a0 = None
        self.last_probe = None
        self.probe_seen = set()
        self.probe_cache = {}

    # ---------- 与 RealSPDC 对齐的预测/修正 ----------
    def _base_lat(self, mem, to, n, lam, p):
        ce = eff_cores(mem)
        svc = self.sm.service_ms(self.fp, type("C", (), {"core": 4, "mem_mb": mem,
                                                         "timeout_s": to})(), n)
        rho = lam * (svc / 1000.0) / max(ce, 0.25)
        wait = svc * rho / max(1 - min(rho, 0.95), 0.05) if rho < 1 else 1e5
        return svc + wait

    def _score(self, mem, to, n, lam, p):
        lat = (self._base_lat(mem, to, n, lam, p)
               * math.exp(self.rho_env + self.rho_cfg.get((mem, to), 0.0)))
        rss = p.rss_mb * math.exp(self.rho_rss) * math.exp(2.0 * p.std.get("log_rss", 0.5))
        if rss > mem:
            return -1e3 - (rss - mem) / max(mem, 1)
        lat_ucb = lat * math.exp(1.5 * p.std.get("log_t1", 0.5))
        ok = lat_ucb <= to * 1000.0
        billed = min(lat, to * 1000.0)
        cost = self.sm.cost_usd(type("C", (), {"mem_mb": mem, "timeout_s": to})(), billed)
        return (REWARD_WEIGHTS["latency"] * (1 - min(billed / 3000.0, 1))
                + REWARD_WEIGHTS["cost"] * (1 - min(cost / 1e-4, 1))
                + REWARD_WEIGHTS["sla"] * (1.0 if (lat < 500 and ok) else 0.0)
                + REWARD_WEIGHTS["availability"] * (1.0 if ok else 0.0))

    def _absorb(self, obs_lat, succ):
        if self.last is None or obs_lat is None or obs_lat <= 0:
            return
        (mem, to), n, lam, base = self.last
        resid = math.log(max(obs_lat, 1e-3) / max(base, 1e-3))
        self.n_env += 1
        self.rho_env = max(-1.5, min(1.5, self.rho_env + (resid - self.rho_env) / self.n_env))
        key = (mem, to)
        self.rho_cfg[key] = max(-1.5, min(1.5, 0.7 * self.rho_cfg.get(key, 0.0)
                                          + 0.3 * (resid - self.rho_env)))
        self.n_obs[key] = self.n_obs.get(key, 0) + 1
        if succ is not None and succ < 0.5:
            self.rho_rss = min(1.5, self.rho_rss + 0.3)
        # 与真机 RealSPDC 一致：成功不衰减 rho_rss
        self.last_succ = 1.0 if succ is None else float(succ)
        self.last_lat = float(obs_lat)
        self.last_base = float(base)

    def _prior_feat(self, p):
        return np.array([
            np.log1p(p.multi), np.log1p(p.rss_mb), np.log1p(max(p.t1_ms, 0.0)),
            p.std.get("log_multi", 0.0), p.std.get("log_rss", 0.0),
            p.std.get("log_t1", 0.0),
        ], dtype=np.float32)

    def _resid(self, a, n, lam, p):
        mem, to = a
        pred_lat = self._base_lat(mem, to, n, lam, p)
        lat_ref = max(3000.0, 2.5 * p.t1_ms)
        last_ratio = 0.0
        if self.last_lat is not None and self.last_base and self.last_base > 1e-6:
            last_ratio = math.log(max(self.last_lat, 1e-3) / self.last_base)
        return np.array([
            math.log(max(mem, 1) / 1024.0),
            math.log(max(to, 1) / 900.0),
            np.clip(math.log(max(pred_lat, 1.0) / lat_ref), -5.0, 5.0),
            np.clip(math.log(max(p.rss_mb, 1.0) / max(mem, 1)), -5.0, 5.0),
            self.rho_env,
            self.rho_cfg.get(a, 0.0),
            float(self.last_succ),
            np.clip(last_ratio, -5.0, 5.0),
            min(self.n_obs.get(a, 0), 10) / 10.0,
            self.window_idx / max(self.n_steps or 64, 1),
        ], dtype=np.float32)

    def _build_obs(self, n, lam, hist, a0):
        # base 48 用当前 n/lam；prior/residual 用上一次决策的 n/lam/p（复现 sim 口径）
        self.builder._hist = {
            "lat": float(hist.get("lat") or 0.0),
            "cost": float(hist.get("cost") or 0.0),
            "succ": float(hist.get("succ", 1.0)),
            "cold": float(hist.get("cold") or 0.0),
            "var": float(hist.get("var") or 0.0),
        }
        self.builder._lam_hist = list(self._lam_hist)
        self.builder._last_action = self._last_chosen_sim
        obs48 = self.builder._obs(n, lam)
        a_feat = self._last_chosen if self._last_chosen is not None else a0
        n_feat = self._prev_n if self._prev_n is not None else n
        lam_feat = self._prev_lam if self._prev_lam is not None else lam
        p_feat = self._prev_p if self._prev_p is not None else self.prior.predict(
            self.fp.name, n_feat)
        return np.concatenate([np.asarray(obs48, dtype=np.float32),
                               self._prior_feat(p_feat),
                               self._resid(a_feat, n_feat, lam_feat, p_feat)]).astype(np.float32)

    def _probe_reward(self, mem, to, lat, succ, lam):
        """把单请求 probe 外推成**当前负载**下的窗口延迟，再算 reward。

        真机 probe 只能发 1 个请求；sim 的 env.probe 是在当前 arrivals 下整窗评估。
        直接用单请求 reward 会系统性高估（尤其 matmul），这里用测得的 service
        时间 + 当前 lam 做排队外推，尽量对齐 sim 的 probe 语义。
        """
        if lat is None:
            return -1e6
        ce = eff_cores(mem)
        svc = float(lat)
        rho = lam * (svc / 1000.0) / max(ce, 0.25)
        if rho >= 2.0:
            # 明显过载：单请求 probe 看不到排队，直接按失败处理
            lat_full, succ_eff = 1e5, 0.0
        else:
            wait = svc * rho / max(1 - min(rho, 0.8), 0.2)
            lat_full = svc + wait
            succ_eff = 0.0 if lat_full > to * 1000.0 else (succ or 0.0)
        cfg = type("C", (), {"mem_mb": mem, "timeout_s": to})()
        cost = self.sm.cost_usd(cfg, min(lat_full, to * 1000.0)) * self.probe_reps
        fail = int(round((1 - succ_eff) * self.probe_reps))
        return reward_of([lat_full] * self.probe_reps, cost, self.probe_reps,
                         fail, 0, lat_ref=3000.0)

    def _prior_order(self, n, lam, p, actions):
        """真机 16 档上的 prior 顺序（对齐 sim 的 mem→timeout 语义）。

        sim 的 prior_candidates 顺序是：prior 配置 → mem 上调 → mem 下调 →
        core → timeout；真机没有 core 轴，这里保留 mem/timeout，最后按 score
        补上剩余档位。a0 会在 choose 里被排除，避免 probe 当前配置。
        """
        _, mem0, to0 = p.config()
        mem0, to0 = _bucket_mem(mem0), _bucket_to(to0)
        raw = [(mem0, to0)]
        raw += [(m, to0) for m in (256, 512, 1024, 128, 256, 512)]
        raw += [(mem0, t) for t in (120, 300, 900)]
        order, seen = [], set()
        for a in raw:
            if a in actions and a not in seen:
                order.append(a)
                seen.add(a)
        rest = sorted([a for a in actions if a not in seen],
                      key=lambda a: self._score(*a, n, lam, p), reverse=True)
        return order + rest

    def choose(self, n, lam, hist, probe_fn=None, mem_cap=None):
        hist = hist or {}
        lat = hist.get("lat") if hist.get("valid", True) else None
        succ = hist.get("succ")
        self._absorb(lat, succ)

        p = self.prior.predict(self.fp.name, n)
        actions = [a for a in REAL_ACTIONS if mem_cap is None or a[0] <= mem_cap]
        a0 = max(actions, key=lambda a: self._score(*a, n, lam, p))
        obs = self._build_obs(n, lam, hist, a0)
        act = int(self.model.predict(obs, deterministic=True)[0])

        chosen = a0
        self.last_probe = None
        cand = None
        if act == 1:
            ups = [a for a in actions if a[1] == a0[1] and a[0] > a0[0]]
            cand = min(ups, key=lambda a: a[0]) if ups else None
        elif act == 2:
            dns = [a for a in actions if a[1] == a0[1] and a[0] < a0[0]]
            cand = max(dns, key=lambda a: a[0]) if dns else None
        elif act == 3:
            _, mem0, to0 = p.config()
            prior_cfg = (_bucket_mem(mem0), _bucket_to(to0))
            order = [a for a in self._prior_order(n, lam, p, actions)
                     if a != a0 and a != prior_cfg]
            cand = next((a for a in order if a not in self.probe_seen), None)

        if act in (1, 2, 3) and cand is not None and probe_fn is not None:
            mem_p, to_p = cand
            cached = (mem_p, to_p) in self.probe_cache
            if cached:
                lat_p, succ_p = self.probe_cache[(mem_p, to_p)]
                wall = 0.0
            else:
                lat_p, succ_p, wall = probe_fn(mem_p, to_p, n)
                self.probe_invocations += self.probe_reps
                self.probe_wall_s += wall
                self.probe_cache[(mem_p, to_p)] = (lat_p, succ_p)
            self.probe_seen.add((mem_p, to_p))
            r_p = self._probe_reward(mem_p, to_p, lat_p, succ_p, lam)
            pred_lat_a0 = (self._base_lat(*a0, n, lam, p)
                           * math.exp(self.rho_env + self.rho_cfg.get(a0, 0.0)))
            # _base_lat 在 rho>=1 时返回 1e5 哨兵；用函数 SLO / 上窗实测做上界，
            # 避免“哨兵很大 → 任何 probe 都显得更好”的伪切换。
            baseline_lat = min(pred_lat_a0, self.lat_ref)
            if self._last_chosen == a0 and self.last_lat is not None:
                baseline_lat = min(baseline_lat, float(self.last_lat))
            better = (lat_p is not None and succ_p is not None
                      and succ_p >= 0.5 and lat_p <= to_p * 1000.0
                      and lat_p < baseline_lat * 0.85)
            self.last_probe = {"mem": mem_p, "timeout": to_p, "lat": lat_p,
                               "succ": succ_p, "reward": r_p, "cached": cached,
                               "pred_lat_a0": pred_lat_a0, "better": bool(better)}
            if better:
                chosen = cand

        self.last = (chosen, n, lam, self._base_lat(*chosen, n, lam, p))
        self.last_action_taken = act
        self.last_a0 = a0
        self._prev_n, self._prev_lam, self._prev_p = n, lam, p
        self._last_chosen = chosen
        self._last_chosen_sim = CONFIG.get_action_id(4, chosen[0], chosen[1])
        self._lam_hist = [self._lam_hist[-1], lam]
        self.window_idx += 1
        return chosen


class RealBO:
    """真机 BO 基线：GP-EI 在 16 档 mem×timeout 上做在线探测（deploy+invoke）。

    与 BOPolicy 同机制；输入仅 (n, lam)，不含静态特征。每窗 budget 次真实探测。
    """

    def __init__(self, fp, sm, prior, act_name, spec, budget=2, probe_reps=1,
                 lat_ref=3000.0, seed=0):
        self.fp, self.sm = fp, sm
        self.act_name, self.spec = act_name, spec
        self.budget = max(1, int(budget))
        self.probe_reps = int(probe_reps)
        self.lat_ref = float(lat_ref)
        self.rng = np.random.RandomState(seed)
        self.X, self.y = [], []
        self.probe_invocations = 0
        self.probe_wall_s = 0.0
        self.deploy_count = 0
        self._cfg_feat = np.array([[m / 1024.0, math.log(t) / math.log(900)] for (m, t) in REAL_ACTIONS])

    def _probe_reward(self, mem, to, lat, succ):
        if lat is None:
            return -1e6
        cost = (mem / 1024.0) * (min(lat, to * 1000.0) / 1000.0) * 1.66667e-5 * self.probe_reps
        return reward_of([lat] * self.probe_reps, cost, self.probe_reps,
                         int(round((1 - (succ or 0)) * self.probe_reps)), 0, lat_ref=self.lat_ref)

    def choose(self, n, lam, hist, probe_fn=None, mem_cap=None):
        idx = [i for i, (m, _) in enumerate(REAL_ACTIONS) if mem_cap is None or m <= mem_cap]
        ctx = np.array([math.log(max(n, 1.0)) / math.log(1e7), min(lam / 10.0, 2.0)])
        Xg = np.hstack([self._cfg_feat[idx], np.tile(ctx, (len(idx), 1))])
        acts = []
        n_init = 1 if self.budget >= 1 else 0
        for j in self.rng.choice(len(idx), size=min(n_init, len(idx)), replace=False):
            a = idx[int(j)]
            mem, to = REAL_ACTIONS[a]
            lat, suc, wall = probe_fn(mem, to, n)
            self.probe_invocations += self.probe_reps
            self.probe_wall_s += wall
            acts.append(a)
            self.X.append(Xg[list(idx).index(a)])
            self.y.append(self._probe_reward(mem, to, lat, suc))
        while len(acts) < self.budget:
            gp = GaussianProcessRegressor(kernel=Ck(1.0) * Matern(nu=2.5),
                                          normalize_y=True, alpha=1e-6, random_state=0)
            gp.fit(np.array(self.X), np.array(self.y))
            mu, sd = gp.predict(Xg, return_std=True)
            sd = np.maximum(sd, 1e-9)
            best = max(self.y)
            z = (mu - best) / sd
            ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)
            cand = [int(j) for j in np.argsort(ei)[::-1] if idx[int(j)] not in acts]
            if not cand:
                break
            a = idx[cand[0]]
            mem, to = REAL_ACTIONS[a]
            lat, suc, wall = probe_fn(mem, to, n)
            self.probe_invocations += self.probe_reps
            self.probe_wall_s += wall
            acts.append(a)
            self.X.append(Xg[list(idx).index(a)])
            self.y.append(self._probe_reward(mem, to, lat, suc))
        return REAL_ACTIONS[acts[int(np.argmax(self.y[-len(acts):]))]]


def reward_of(lat_ms, cost_usd, n_req, n_fail, n_cold, lat_ref=3000.0):
    """与 env 同公式，但延迟按**函数相对 SLO** `lat_ref` 归一（重函数不再饱和为 0）。"""
    if n_req == 0:
        return REWARD_WEIGHTS["latency"] + REWARD_WEIGHTS["cost"] + REWARD_WEIGHTS["sla"] \
            + REWARD_WEIGHTS["availability"]
    if not lat_ms:                     # 全部失败：无成功延迟样本
        mean_lat, p95 = 1e9, 1e9
    else:
        mean_lat = sum(lat_ms) / len(lat_ms)
        p95 = sorted(lat_ms)[max(0, min(len(lat_ms) - 1, int(round(0.95 * (len(lat_ms) - 1)))))]
    cost_per_req = cost_usd / n_req
    succ = (n_req - n_fail) / n_req
    return (REWARD_WEIGHTS["latency"] * (1 - min(mean_lat / max(lat_ref, 1.0), 1))
            + REWARD_WEIGHTS["cost"] * (1 - min(cost_per_req / 1e-4, 1))
            + REWARD_WEIGHTS["sla"] * (1.0 if (p95 < lat_ref and succ > 0.5) else 0.0)
            + REWARD_WEIGHTS["availability"] * succ)


def run_real(fn_name, policies, pattern, windows, seed, act_name,
             probe_budget=2, probe_reps=1, overload_window=-1, overload_factor=2.0,
             force_probe_every=0, quota_drop_window=-1, quota_drop_max_mem=512,
             residual_model=None):
    prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    if fn_name not in prof:
        raise SystemExit(f"{fn_name} 不在 profiles.json；真机 C 需要同函数在 sim 契约中存在")
    fp = prof[fn_name]
    sm = ServiceModel({fn_name: fp})
    spec = FUNCS.get(fn_name)
    if not spec:
        raise SystemExit(f"没有 {fn_name} 的 deploy 规格")
    prior = StaticPrior.fit(exclude={fn_name})
    n_lo = int(spec.get("n_lo", fp.n_lo))
    n_hi = int(spec.get("n_hi", fp.n_hi))
    ref_cfg = type("C", (), {"core": 4, "mem_mb": 512, "timeout_s": 900})()
    lat_ref = max(3000.0, 2.5 * sm.service_ms(fp, ref_cfg, n_hi))
    pol = Policies(fp, sm, prior)
    print(f"lat_ref={lat_ref:.0f}ms (relative SLO)")
    wl = RealWorkload(pattern, n_lo, n_hi, seed=seed)

    print(f"deploy {act_name} ({fn_name}) kind={KIND}")
    deploy(act_name, spec, 256, 60)
    invoke(act_name, spec["event"](n_lo))    # warmup

    SPDC = {"history_correct", "correct_probe", "probe_random_order",
            "prior_order", "random_order"}
    BO = {"bo_online"}
    RESIDUAL = {"spdc_residual"}
    rows = []
    for pname in policies:
        hist = {"lat": 0.0, "cost": 0.0, "succ": 1.0, "cold": 0.0}
        wl = RealWorkload(pattern, n_lo, n_hi, seed=seed)   # 每策略同轨迹
        lastbox = {"cfg": None}
        spdc = None
        rbo = None
        rr = None
        if pname in BO:
            rbo = RealBO(fp, sm, prior, act_name, spec, budget=probe_budget,
                         probe_reps=probe_reps, lat_ref=lat_ref)
        if pname in SPDC:
            budget = 0 if pname == "history_correct" else probe_budget
            order = "random" if pname in ("probe_random_order", "random_order") else "prior"
            force = 1 if pname in ("prior_order", "random_order") else force_probe_every
            spdc = RealSPDC(fp, sm, prior, act_name, spec, budget=budget,
                            probe_reps=probe_reps, order=order, lat_ref=lat_ref,
                            force_probe_every=force)
        elif pname in RESIDUAL:
            if not residual_model:
                raise SystemExit("spdc_residual 需要 --residual-model")
            rr = RealResidualPolicy(fp, sm, prior, residual_model,
                                    lat_ref=lat_ref, probe_reps=probe_reps)

        owner = rbo if rbo is not None else (spdc if spdc is not None else rr)

        def probe_fn(mem, to, nn, _o=owner):
            deploy(act_name, spec, mem, to)
            if _o is not None:
                _o.deploy_count += 1
            lastbox["cfg"] = (mem, to)
            ev = spec["event"](nn)
            t0 = time.perf_counter()
            lats, okc = [], 0
            for _ in range(probe_reps):
                w, dur, cold, ok = invoke(act_name, ev)
                if ok:
                    lats.append(dur if dur is not None else w)
                    okc += 1
            wall = (time.perf_counter() - t0) * 1000.0
            return (sum(lats) / len(lats) if lats else None), okc / max(probe_reps, 1), wall

        for t in range(windows):
            lam, n, arrivals = wl.window(t)
            if overload_window == t and overload_factor > 1:
                arrivals = min(int(arrivals * overload_factor), 160)
            cap = quota_drop_max_mem if (quota_drop_window >= 0 and t >= quota_drop_window) else None
            if rbo is not None:
                mem, to = rbo.choose(n, lam, hist, probe_fn, mem_cap=cap)
            elif spdc is not None:
                mem, to = spdc.choose(n, lam, hist, probe_fn, mem_cap=cap)
            elif rr is not None:
                mem, to = rr.choose(n, lam, hist, probe_fn, mem_cap=cap)
            else:
                mem, to = getattr(pol, pname)(n, lam, hist)
                if cap is not None and mem > cap:
                    mem = cap
            if (mem, to) != lastbox["cfg"]:
                deploy(act_name, spec, mem, to)
                if owner is not None:
                    owner.deploy_count += 1
                lastbox["cfg"] = (mem, to)
            ev = spec["event"](n)
            if arrivals > 0:
                with ThreadPoolExecutor(max_workers=min(arrivals, 16)) as ex:
                    res = list(ex.map(lambda _: invoke(act_name, ev), range(arrivals)))
            else:
                res = []
            lats = [(r[1] if r[1] is not None else r[0]) for r in res if r[3]]
            n_req = len(res)
            n_fail = sum(1 for r in res if not r[3])
            n_cold = sum(1 for r in res if r[2])
            cost = sum((mem / 1024.0) * (min((r[1] if r[1] is not None else r[0]), to * 1000.0) / 1000.0)
                       * 1.66667e-5 for r in res if r[3])
            r = reward_of(lats, cost, n_req, n_fail, n_cold, lat_ref=lat_ref)
            succ = ((n_req - n_fail) / n_req) if n_req else 1.0
            hist = {
                "lat": (sum(lats) / len(lats)) if lats else None,
                "cost": (cost / max(n_req, 1)) if n_req else 0.0,
                "succ": succ,
                "cold": (n_cold / max(n_req, 1)) if n_req else 0.0,
                "var": float(np.var(lats)) if len(lats) > 1 else 0.0,
                "valid": bool(lats),
            }
            row = {"policy": pname, "t": t, "lam": lam, "n": n, "arrivals": arrivals,
                   "mem": mem, "timeout": to, "reward": round(r, 4), "success": round(succ, 3),
                   "cold": n_cold,
                   "mean_lat_ms": round(hist["lat"], 1) if hist["lat"] is not None else None}
            if spdc is not None:
                row.update({"probe_invocations": spdc.probe_invocations,
                            "probe_wall_s": round(spdc.probe_wall_s / 1000.0, 3),
                            "deploy_count": spdc.deploy_count})
            elif rr is not None:
                pr = rr.last_probe or {}
                row.update({"probe_invocations": rr.probe_invocations,
                            "probe_wall_s": round(rr.probe_wall_s / 1000.0, 3),
                            "deploy_count": rr.deploy_count,
                            "residual_action": rr.last_action_taken,
                            "a0_mem": rr.last_a0[0], "a0_timeout": rr.last_a0[1],
                            "probe_mem": pr.get("mem"), "probe_timeout": pr.get("timeout"),
                            "probe_lat_ms": pr.get("lat"), "probe_succ": pr.get("succ"),
                            "probe_reward": (round(pr["reward"], 4)
                                             if pr.get("reward") is not None else None),
                            "probe_cached": pr.get("cached"),
                            "probe_pred_lat_a0": (round(pr["pred_lat_a0"], 1)
                                                  if pr.get("pred_lat_a0") is not None
                                                  else None),
                            "probe_better": pr.get("better"),
                            "rho_env": round(rr.rho_env, 4),
                            "rho_rss": round(rr.rho_rss, 4)})
            rows.append(row)
            extra = ""
            if spdc is not None:
                extra = f" probes={spdc.probe_invocations} deploys={spdc.deploy_count}"
            elif rr is not None:
                extra = (f" act={rr.last_action_taken} "
                         f"a0=({rr.last_a0[0]},{rr.last_a0[1]}) "
                         f"probes={rr.probe_invocations} deploys={rr.deploy_count}")
            elif rbo is not None:
                extra = f" probes={rbo.probe_invocations} deploys={rbo.deploy_count}"
            lat_s = f"{hist['lat']:.0f}" if hist["lat"] is not None else "NA"
            print(f"  [{pname:16}] t={t:2} n={n:8.0f} arr={arrivals:2} cfg=({mem},{to}) "
                  f"reward={r:+.3f} succ={succ:.2f} lat={lat_s}ms cold={n_cold}{extra}")
    return rows


def selftest():
    prof = {p["name"]: FunctionProfile(p) for p in load_profiles()}
    fp = prof["fb_matmul"]
    sm = ServiceModel({"fb_matmul": fp})
    pol = Policies(fp, sm)
    wl = RealWorkload("sine", fp.n_lo, fp.n_hi, seed=0)
    print(f"selftest: {len(REAL_ACTIONS)} 档；fb_matmul n∈[{fp.n_lo},{fp.n_hi}]")
    for t in range(4):
        lam, n, arr = wl.window(t)
        print(f"  t={t} lam={lam:.2f} n={n:.0f} arrivals={arr} | "
              f"default={pol.provider_default(n,lam,{})} random={pol.random(n,lam,{})} "
              f"greedy={pol.greedy(n,lam,{})} genie={pol.genie_fixed(n,lam,{})}")
    r = reward_of([100.0, 600.0, 1500.0], 3e-4, 3, 0, 1)
    r_bad = reward_of([50000.0], 1e-3, 1, 1, 0)
    print(f"  reward(good)={r:.3f}  reward(bad)={r_bad:.3f}  (good>bad: {r > r_bad})")
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--function", default="fb_matmul")
    ap.add_argument("--functions", nargs="*", default=None,
                    help="多函数扩规模：覆盖 --function")
    ap.add_argument("--policies", nargs="*",
                    default=["provider_default", "random", "greedy", "genie_fixed",
                             "prior_only", "history_correct", "correct_probe", "probe_random_order"])
    ap.add_argument("--pattern", default="sine", choices=list(PATTERNS))
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-budget", type=int, default=2)
    ap.add_argument("--probe-reps", type=int, default=1)
    ap.add_argument("--sessions", type=int, default=1)
    ap.add_argument("--overload-window", type=int, default=-1)
    ap.add_argument("--overload-factor", type=float, default=2.0)
    ap.add_argument("--force-probe-every", type=int, default=0)
    ap.add_argument("--quota-drop-window", type=int, default=-1)
    ap.add_argument("--quota-drop-max-mem", type=int, default=512)
    ap.add_argument("--no-resume", action="store_true",
                    help="不读已有 JSON，全部重跑（默认从已完成 session 断点续跑）")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    random.seed(a.seed)
    os.makedirs(OUTDIR, exist_ok=True)
    functions = a.functions or [a.function]
    resume = not a.no_resume
    for fn in functions:
        act = "ow_c_" + fn
        fp = os.path.join(OUTDIR, f"ow_c_{fn}_{a.pattern}.json")
        prev = {}
        if resume and os.path.exists(fp):
            d0 = json.load(open(fp))
            if (d0.get("pattern") == a.pattern and d0.get("windows") == a.windows
                    and d0.get("probe_budget") == a.probe_budget):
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
            new_rows = run_real(fn, a.policies, a.pattern, a.windows,
                                a.seed + s, act, probe_budget=a.probe_budget,
                                probe_reps=a.probe_reps, overload_window=a.overload_window,
                                overload_factor=a.overload_factor,
                                force_probe_every=a.force_probe_every,
                                quota_drop_window=a.quota_drop_window,
                                quota_drop_max_mem=a.quota_drop_max_mem)
            for r in new_rows:
                r["session"] = s
            all_rows = [r for r in all_rows if r.get("session") != s] + new_rows
            json.dump({"function": fn, "pattern": a.pattern, "windows": a.windows,
                       "seed": a.seed, "sessions": a.sessions,
                       "probe_budget": a.probe_budget, "probe_reps": a.probe_reps,
                       "overload_window": a.overload_window,
                       "overload_factor": a.overload_factor,
                       "quota_drop_window": a.quota_drop_window,
                       "quota_drop_max_mem": a.quota_drop_max_mem, "rows": all_rows},
                      open(fp, "w"), indent=1, ensure_ascii=False)
        print("写盘:", fp)


if __name__ == "__main__":
    main()
