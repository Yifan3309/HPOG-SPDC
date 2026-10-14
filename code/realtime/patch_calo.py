#!/usr/bin/env python3
"""对 CALO 仿真器做**最小适配改造**（幂等，自动备份）。

改两处（都在 ~/serverless/corpora/calo/rl_optimizer/）
  1. benchmark_features.py
     · DEFAULT_BENCHMARKS 可由环境变量 CALO_BENCHMARKS 覆盖
     · _get_benchmark_path 增加 fallback：SeBS 目录找不到时，去 CALO_PROBES
       （默认 serverless_exp/probes）找 <name>.py
  2. action_space.py
     · 增加预设 ours_x64_3 = memory{256,512,1024,2048} × x64 × timeout{60}
       （与 ow_calibrate.py 的默认标定网格一致）

用法
  python3 code/realtime/patch_calo.py --dry-run
  python3 code/realtime/patch_calo.py
  python3 code/realtime/patch_calo.py --revert
"""
import argparse
import os
import shutil
import sys

CALO = os.path.expanduser("~/serverless/corpora/calo")
BF = os.path.join(CALO, "rl_optimizer", "benchmark_features.py")
AS = os.path.join(CALO, "rl_optimizer", "action_space.py")
PROBES = os.path.expanduser("~/serverless_exp/probes")

OLD_LIST = '''    DEFAULT_BENCHMARKS = [
        "110.dynamic-html",
        "120.uploader",
        "210.thumbnailer",
        "311.compression",
        "411.image-recognition",
    ]'''

NEW_LIST = '''    # [patched] 可由 CALO_BENCHMARKS 覆盖
    DEFAULT_BENCHMARKS = [
        b.strip() for b in os.environ.get(
            "CALO_BENCHMARKS",
            "110.dynamic-html,120.uploader,210.thumbnailer,"
            "311.compression,411.image-recognition").split(",") if b.strip()
    ]'''

OLD_PATH = '''        category = category_dirs.get(benchmark_name[0])
        if category is None:
            return None
        benchmark_path = self.benchmarks_dir / category / benchmark_name
        return benchmark_path if benchmark_path.exists() else None'''

NEW_PATH = '''        category = category_dirs.get(benchmark_name[0])
        if category is not None:
            benchmark_path = self.benchmarks_dir / category / benchmark_name
            if benchmark_path.exists():
                return benchmark_path
        # [patched] fallback：我们的探针目录（每函数一个 <name>.py）
        probes = Path(os.environ.get("CALO_PROBES") or _DEFAULT_PROBES)
        cand = probes / f"{benchmark_name}.py"
        return cand if cand.exists() else None'''

ANCHOR = "from .codebert_analyzer import CodeBERTAnalyzer"
INJECT = ('import os\n'
          'from .codebert_analyzer import CodeBERTAnalyzer\n'
          '\n'
          '# [patched] 我们重标定用的探针目录\n'
          '_DEFAULT_PROBES = os.environ.get("CALO_PROBES_DEFAULT", '
          '"' + PROBES + '")\n')

# ---- 进度上报：加"时间触发" ----
OLD_FREQ = """        self.report_freq_steps = max(1, report_freq_steps)
        self.progress_label = progress_label"""
NEW_FREQ = """        self.report_freq_steps = max(1, report_freq_steps)
        self.progress_label = progress_label
        # [patched] 时间触发：距上次上报超过 N 秒也报（长训练里保证有动静）
        self.report_min_seconds = float(os.environ.get("CALO_REPORT_SECONDS", "60"))
        self._last_report_time = time.time()"""

OLD_GUARD = """        if not force and self.num_timesteps < self.next_report_timestep:
            return"""
NEW_GUARD = """        if not force and self.num_timesteps < self.next_report_timestep:
            # [patched] 没到步数阈值时，若距上次上报已超 N 秒也要报
            if (time.time() - self._last_report_time) < self.report_min_seconds:
                return"""

OLD_STAMP = """        self.last_reported_timestep = self.num_timesteps
        while self.next_report_timestep <= self.num_timesteps:"""
NEW_STAMP = """        self.last_reported_timestep = self.num_timesteps
        self._last_report_time = time.time()      # [patched]
        while self.next_report_timestep <= self.num_timesteps:"""

# ---- 给 surrogate 加预测缓存（每步 × 每个到达 都调 LightGBM，是最大瓶颈）----
OLD_INIT = """        self.metadata: Dict[str, Any] = {}
        self.warm_mean_model = None"""
NEW_INIT = """        self.metadata: Dict[str, Any] = {}
        self._pred_cache = {}          # [patched] payload→预测 缓存
        self.warm_mean_model = None"""

OLD_PRED = """        if model is None:
            return None
        frame = pd.DataFrame([payload])"""
NEW_PRED = """        if model is None:
            return None
        # [patched] payload 取值空间很小（benchmark×mem×timeout[×concurrency]），
        # 环境每步对每个到达都调用它 —— 缓存后几千次压成几十次
        _k = (id(model),
              tuple(sorted((str(k), str(v)) for k, v in payload.items())),
              bool(exp_transform))
        if _k in self._pred_cache:
            return self._pred_cache[_k]
        frame = pd.DataFrame([payload])"""

OLD_RET = """        return float(max(prediction, 1e-6))"""
NEW_RET = """        _out = float(max(prediction, 1e-6))
        self._pred_cache[_k] = _out     # [patched]
        return _out"""

OLD_ANALYZER = """            if self.codebert_analyzer is None:
                self.codebert_analyzer = CodeBERTAnalyzer.get_shared(
                    embed_dim=self.code_feature_dim
                )"""
NEW_ANALYZER = """            if self.codebert_analyzer is None:
                # [patched] CALO_CODE_ANALYZER=hpog 时用我们的 HPOG 特征
                if os.environ.get("CALO_CODE_ANALYZER") == "hpog":
                    from .hpog_analyzer import HPOGAnalyzer
                    self.codebert_analyzer = HPOGAnalyzer.get_shared(
                        embed_dim=self.code_feature_dim)
                else:
                    self.codebert_analyzer = CodeBERTAnalyzer.get_shared(
                        embed_dim=self.code_feature_dim
                    )"""

OLD_FIND = """        filenames = ("handler.py", "function.py", "index.py", "__init__.py")
        for parent in (benchmark_path / "python", benchmark_path):"""
NEW_FIND = """        # [patched] 我们自己的探针是**扁平单文件**，直接当入口
        if benchmark_path.is_file():
            return benchmark_path
        filenames = ("handler.py", "function.py", "index.py", "__init__.py")
        for parent in (benchmark_path / "python", benchmark_path):"""

OLD_PRESET = ('        "calibrated_x64_8": {\n'
              '            "memory_options": [512, 1024, 2048, 3008],\n'
              '            "architecture_options": ["x64"],\n'
              '            "timeout_options": [120, 300],\n'
              '        },')
NEW_PRESET = OLD_PRESET + ('\n'
                           '        # [patched] 与 ow_calibrate.py 的默认网格一致\n'
                           '        "ours_x64_3": {\n'
                           '            "memory_options": [128, 256, 512],\n'
                           '            "architecture_options": ["x64"],\n'
                           '            "timeout_options": [60],\n'
                           '        },')


def do(path, pairs, tag, dry):
    if not os.path.exists(path):
        print(f"  [skip] 找不到 {path}"); return True
    s = open(path, encoding="utf-8").read()
    if "[patched]" in s:
        print(f"  [ok]  {os.path.basename(path)} 已打过补丁"); return True
    for old, _ in pairs:
        if old not in s:
            print(f"  [FAIL] {os.path.basename(path)} 找不到锚点：{str(old)[:50]}...")
            return False
    print(f"  [改]  {os.path.basename(path)}：{tag}")
    if dry: return True
    shutil.copy2(path, path + ".bak")
    for old, new in pairs:
        s = s.replace(old, new, 1)
    assert "[patched]" in s
    open(path, "w", encoding="utf-8").write(s)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    if a.revert:
        for f in (BF, AS):
            if os.path.exists(f + ".bak"):
                shutil.copy2(f + ".bak", f); print(f"已恢复 {f}")
        return 0
    print(f"CALO: {CALO}")
    SS = os.path.join(CALO, "rl_optimizer", "state_space.py")
    ok = do(BF, [(ANCHOR, INJECT), (OLD_LIST, NEW_LIST), (OLD_PATH, NEW_PATH),
                 (OLD_FIND, NEW_FIND)],
            "benchmark 名可覆盖 + 探针 fallback + 扁平文件入口", a.dry_run)
    LG = os.path.join(CALO, "rl_optimizer", "lightgbm_service_surrogate.py")
    if ok:
        ok = do(LG, [(OLD_INIT, NEW_INIT), (OLD_PRED, NEW_PRED), (OLD_RET, NEW_RET)],
                "surrogate 预测缓存", a.dry_run) and ok
    PP = os.path.join(CALO, "rl_optimizer", "pure_ppo.py")
    if ok:
        src_pp = open(PP, encoding="utf-8").read()
        if "import os" not in src_pp.split("\n\n")[0]:
            if not a.dry_run and "[patched] 时间触发" not in src_pp:
                shutil.copy2(PP, PP + ".bak")
                open(PP, "w", encoding="utf-8").write("import os\n" + src_pp)
            print("  [改]  pure_ppo.py：补 import os")
        ok = do(PP, [(OLD_FREQ, NEW_FREQ), (OLD_GUARD, NEW_GUARD), (OLD_STAMP, NEW_STAMP)],
                "进度加 60s 时间触发", a.dry_run) and ok
    if ok:
        src = open(SS, encoding="utf-8").read()
        if "import os" not in src.split("\n\n")[0]:
            if not a.dry_run and "[patched]" not in src:
                shutil.copy2(SS, SS + ".bak")
                open(SS, "w", encoding="utf-8").write("import os\n" + src)
            print("  [改]  state_space.py：补 import os")
        ok = do(SS, [(OLD_ANALYZER, NEW_ANALYZER)], "可选 HPOG analyzer", a.dry_run) and ok
    ok = do(AS, [(OLD_PRESET, NEW_PRESET)], "新增预设 ours_x64_3", a.dry_run) and ok
    print("\n" + ("完成（dry-run）" if a.dry_run else "完成") if ok else "有失败项")
    if ok and not a.dry_run:
        print('\n运行：')
        print('  cd ~/serverless/corpora/calo')
        print('  CALO_BENCHMARKS="np_dot,np_matmul,np_einsum,np_sort,py_loop" \\')
        print(f'  CALO_PROBES="{PROBES}" \\')
        print('  /home/fan/miniconda3/envs/mamba/bin/python -m rl_optimizer.cli run config/rl_experiments/supplementary_ours.json --seed 42')
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
