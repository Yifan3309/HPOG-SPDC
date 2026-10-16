"""离线 import_ms 测量：把冷启动 init 的**离线代理**扩到全部函数（P0-③ 主路线）。

背景：`results/realtime/import_ms.json` 只覆盖 probe 层；ENV_SPEC §6 缺口 #1 是
公开层 init_ms 缺失（现用 corpus 均值 fallback）。真机冷启动（ow_coldstart.py）
对公开层需要 zip 打包 + 数据挂载，成本高 → 主路线用 docker 内 import 计时
（ow_coldstart.py 已验证离线 import_ms 与真机 initTime 对应），真机只抽查核验。

方法：对每个函数，在测量镜像内以**唯一模块名**多次 import 源文件，计时取中位数。
与 import_ms.json 同格式（name / import_ms / import_ms_all / rss_mb）。

用法：
    python3 code/measure/import_sweep.py --selftest
    python3 code/measure/import_sweep.py --dry-run --limit 3
    python3 code/measure/import_sweep.py                    # 全量（公开层 + probes）
    python3 code/measure/import_sweep.py --only xfb_text_encrypt np_dot

产出：results/realtime/import_ms_public.json（增量落盘，断点续跑）
"""

import argparse
import json
import os
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from paths import ROOT, RESULTS          # noqa: E402
from targets import all_targets          # noqa: E402
import run_all as RA                     # noqa: E402  (复用 docker 后端/挂载/镜像约定)

OUT = os.path.join(ROOT, "results", "realtime", "import_ms_public.json")
REPS = 5

# 子进程：真冷 import（独立解释器，numpy/onnxruntime 等依赖不跨 rep 缓存）
_CHILD = r"""
import importlib.util, json, os, resource, sys, time
path, mode = sys.argv[1], sys.argv[2]
if mode == "xfb":
    sys.path.insert(0, "/work/code/drivers")
    from xfbench_adapter import _install_stub
    func_dir = os.path.abspath(path).rsplit("/", 1)[0] + "/"
    os.chdir(func_dir)
    _install_stub(func_dir)
name = "fnmod_cold"
t0 = time.perf_counter()
spec = importlib.util.spec_from_file_location(name, path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
el = (time.perf_counter() - t0) * 1000.0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
print(json.dumps({"ms": round(el, 3), "rss_mb": round(rss, 2)}))
"""

_INNER = r"""
import json, subprocess, sys
path, reps, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
times, rss = [], 0.0
for _ in range(reps):
    p = subprocess.run([sys.executable, "-c", _CHILD_SRC, path, mode],
                       capture_output=True, text=True)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")]
    if not lines:
        raise SystemExit((p.stderr.strip() or "child no output")[-300:])
    d = json.loads(lines[-1])
    times.append(d["ms"]); rss = max(rss, d["rss_mb"])
print(json.dumps({"import_ms_all": times, "rss_mb": round(rss, 2)}))
"""
# 把子进程源码内联进 _INNER（避免容器内文件依赖）
_INNER = _INNER.replace("_CHILD_SRC", repr(_CHILD))


def module_path(t):
    """公开层：目录内同名 .py；probe：probes/{name}.py。"""
    if t.corpus == "probe":
        return os.path.join(ROOT, "probes", f"{t.name}.py"), "plain"
    if os.path.isdir(t.path):
        cand = os.path.join(t.path, f"{t.name.split('_', 2)[-1]}.py")
        if not os.path.exists(cand):
            pys = [f for f in os.listdir(t.path) if f.endswith(".py")]
            cand = os.path.join(t.path, pys[0]) if pys else None
        return (cand, "xfb") if cand else (None, None)
    return (t.path if t.path.endswith(".py") else None), "plain"


def done_set():
    if not os.path.exists(OUT):
        return set()
    out = set()
    for r in json.load(open(OUT)):
        if not r.get("error"):
            out.add(r["name"])
    return out


def measure_one(t):
    src, mode = module_path(t)
    if not src or not os.path.exists(src):
        return dict(name=t.name, corpus=t.corpus, error=f"no module: {src}")
    cpath = RA.to_container(src)
    cmd = ["docker", "run", "--rm", "--network", "none",
           "-v", f"{ROOT}:/work", "-w", "/work", RA.IMAGE,
           "python", "-c", _INNER, cpath, str(REPS), mode]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=RA.DOCKER_ENV)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")]
    if not lines:
        return dict(name=t.name, corpus=t.corpus, error=(p.stderr.strip() or "no output")[-200:])
    d = json.loads(lines[-1])
    times = d["import_ms_all"]
    return dict(name=t.name, corpus=t.corpus,
                import_ms=round(st.median(times), 3), import_ms_all=times,
                rss_mb=d["rss_mb"], backend="docker", reps=REPS)


def merge_probe_results():
    """合并 probe 层旧测量（import_ms.json）到输出，保证契约单一来源。"""
    old = os.path.join(RESULTS, "realtime", "import_ms.json")
    if not os.path.exists(old):
        return []
    rows = json.load(open(old))
    for r in rows:
        r.setdefault("backend", "docker")
        r.setdefault("source", "import_ms.json")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    if args.selftest:
        src, mode = module_path(type("T", (), {"corpus": "probe", "name": "np_dot",
                                               "path": "/x"})())
        print("selftest PASS" if src else "selftest FAIL")
        return 0

    ts = [t for t in all_targets() if t.corpus in ("xfbench", "functionbench", "sebs", "probe")]
    if args.only:
        ts = [t for t in ts if t.name in set(args.only)]
    if args.limit:
        ts = ts[:args.limit]
    done = done_set()
    rows = merge_probe_results()
    done |= {r["name"] for r in rows if not r.get("error")}
    todo = [t for t in ts if t.name not in done]
    print(f"targets={len(ts)} done={len(done & {t.name for t in ts})} todo={len(todo)}")

    if args.dry_run:
        for t in todo[:5]:
            print("  [dry]", t.name, "->", module_path(t))
        return 0

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for i, t in enumerate(todo):
        r = measure_one(t)
        rows.append(r)
        with open(OUT, "w") as f:
            json.dump(rows, f, indent=1)
        status = r.get("import_ms", r.get("error"))
        print(f"[{i + 1}/{len(todo)}] {t.name} import_ms={status}", flush=True)
    ok = [r for r in rows if not r.get("error")]
    print(f"完成: {len(ok)} 函数（含 probe 层 {len([r for r in ok if r.get('source')])}）→ {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
