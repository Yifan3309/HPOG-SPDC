#!/usr/bin/env python3
"""真机核验：在本地 OpenWhisk 上测每个函数的**真实多核缩放**，并与离线结果对照。

背景 / 为什么要"钉线程"
-----------------------
OpenWhisk standalone 给 action 容器的是 `--cpu-shares`（不是 `--cpus`），孤立请求能吃满
整机所有核，所以"内存档"对单请求延迟几乎无影响。要在真机上量化"这个函数能不能吃多核"，
只能**显式控制 BLAS 线程数**：在 `import numpy` 之前注入 OPENBLAS/OMP/MKL_NUM_THREADS，
把同一函数部署成 t1 / t4 两个 action 变体，各测真机自报 compute 时间。

输出
----
  results/realtime/ow_scaling.json   （增量落盘，可续跑）

对照
----
  真机 speedup(t1/t4)  vs  **本仓库数据集 dataset/labels.json 的 multi**（cpuset 口径）
  vs  二值判定：是否"吃得动多核"（≥1.3）

⚠️ 与离线口径的差异（必须写进论文）：离线是 **cgroup cpuset**（真 CPU 限制），
   实机只能控制 **BLAS 线程数**（OpenWhisk 给的是 cpu-shares）。
   因此**判定层面可比、数值层面不可比**。

用法
----
  # 跑全部（默认 t1/t4，每档测 3 次，限流 1.1s/次）
  cd <ROOT>
  python3 analysis/realtime/ow_real.py

  # 自定义
  PROBES=np_dot,np_einsum THREADS=1,2,4 N_MEAS=5 MEM=512 SPACING=1.1 \
      python3 analysis/realtime/ow_real.py

  # 先删掉上一轮的测试 action（__t*），不跑
  CLEANUP_ONLY=1 python3 analysis/realtime/ow_real.py

环境变量
--------
  PROBES       逗号分隔函数名（默认 15 个工作流步骤函数）
  THREADS      逗号分隔线程档（默认 "1,4"）
  N_MEAS       每档测量次数（默认 3）
  MEM          内存 MB（standalone 上限 512，默认 512）
  SPACING      两次调用间隔秒（默认 1.1，规避 standalone 60 次/分钟限流）
  RESUME       1 跳过已测（默认 1）
  CLEANUP      1 跑完删除 __t* 测试 action（默认 1）
  CLEANUP_ONLY 1 只清理不测量
"""
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import owbench as O  # noqa: E402

ROOT = O.ROOT
VFUNCS = os.path.join(HERE, "variants")
OUTDIR = os.path.join(ROOT, "results", "realtime")
OUT = os.path.join(OUTDIR, "ow_scaling.json")

# 15 个工作流步骤函数；n 取与离线 coresweep 同量级
# 要测的函数名；**n 一律从数据集读**，保证与离线同工作点
# （早期版本在这里硬编码了旧 coresweep 的 n，导致全部跨工作点比较 —— 已修）
DEFAULT_NAMES = [
    "np_dot", "np_matmul", "np_tensordot", "np_einsum",
    "np_svd", "np_linalg_solve", "np_qr",
    "np_fft", "np_fft1d", "np_rfft",
    "np_sort", "np_argsort",
    "py_sort", "py_loop", "th_queue",
]


def probes_from_dataset():
    """从 dataset/labels.json 取 (name → n)，只保留要测且 core 已知的。"""
    p = os.environ.get("LABELS", os.path.join(ROOT, "dataset", "labels.json"))
    try:
        rows = {r["name"]: r for r in json.load(open(p))}
    except Exception:
        return {}
    out = {}
    for nm in DEFAULT_NAMES:
        r = rows.get(nm)
        if r and r.get("n"):
            out[nm] = int(r["n"])
    return out

THREADS = [int(x) for x in os.environ.get("THREADS", "1,4").split(",")]
N_MEAS = int(os.environ.get("N_MEAS", "3"))
MEM = int(os.environ.get("MEM", "512"))
SPACING = float(os.environ.get("SPACING", "1.1"))
RESUME = os.environ.get("RESUME", "1") == "1"
CLEANUP = os.environ.get("CLEANUP", "1") == "1"


def probes():
    """测哪些函数、各自什么 n —— n 一律取自数据集（同工作点可比）。"""
    allp = probes_from_dataset()
    if not allp:                       # 数据集缺失时退回旧表并警告
        print("[warn] 读不到 dataset/labels.json，n 将使用旧值（可能与离线工作点不一致）")
        allp = {"np_dot": 500}
    sel = os.environ.get("PROBES")
    if not sel:
        return allp
    keep = set(sel.split(","))
    return {k: v for k, v in allp.items() if k in keep}


def make_variant(name, threads):
    """在源码最前面注入线程数环境变量（必须早于 import numpy）。"""
    os.makedirs(VFUNCS, exist_ok=True)
    src = open(os.path.join(O.FUNCS, f"{name}.py"), encoding="utf-8").read()
    header = (f"import os\n"
              f"os.environ['OPENBLAS_NUM_THREADS'] = '{threads}'\n"
              f"os.environ['OMP_NUM_THREADS'] = '{threads}'\n"
              f"os.environ['MKL_NUM_THREADS'] = '{threads}'\n")
    path = os.path.join(VFUNCS, f"{name}__t{threads}.py")
    open(path, "w").write(header + src)
    return path


def call(act, n, retries=6):
    """带限流退避的单次调用，返回函数自报 compute 毫秒。"""
    for i in range(retries):
        time.sleep(SPACING)
        try:
            return O.invoke(act, {"n": n}, reps=1)[1]
        except RuntimeError as e:
            if "Too many" in str(e) or "429" in str(e):
                time.sleep(5 + 5 * i)
                continue
            raise
    raise RuntimeError(f"{act}: 限流退避后仍失败")


def measure(kind, name, n, threads):
    act = f"{name}__t{threads}"
    O.deploy(act, kind, MEM, path=make_variant(name, threads))
    call(act, n)                                    # warmup（含冷启动）
    call(act, n)                                    # 二次 warm
    return st.median([call(act, n) for _ in range(N_MEAS)])


def offline():
    """离线对照 = **本仓库数据集**（cpuset 口径，单一工作点）。

    ⚠️ 不再用旧的 coresweep_raw.json（--cpus，会虚高核加速），
       否则实机 vs 离线又是口径混用。
    返回 {name: {"speedup": multi}} 以复用原有比较逻辑。
    """
    p = os.environ.get("LABELS", os.path.join(ROOT, "dataset", "labels.json"))
    try:
        rows = json.load(open(p))
    except Exception:
        return {}
    return {r["name"]: {"speedup": r.get("multi"), "n": r.get("n"), "core": r.get("core")}
            for r in rows if r.get("multi") is not None}


def cleanup_lists(kind=None):
    rc, out, _ = O.wsk(["action", "list"])
    todo = [ln.split()[0].split("/")[-1] for ln in out.splitlines()[1:] if "__t" in ln]
    for a in todo:
        O.wsk(["action", "delete", a])
    print(f"[cleanup] 删除 {len(todo)} 个测试 action")


def load_done():
    if RESUME and os.path.exists(OUT):
        try:
            return {r["name"]: r for r in json.load(open(OUT))}
        except Exception:
            pass
    return {}


def main():
    if os.environ.get("CLEANUP_ONLY") == "1":
        O.ping()
        cleanup_lists()
        return

    O.ping()
    kind = O.detect_kind()
    off = offline()
    done = load_done()
    print(f"kind={kind}  mem={MEM}  threads={THREADS}  N_MEAS={N_MEAS}  spacing={SPACING}s\n")
    print(f"{'function':16} {'n':>8} {'真机t1':>9} {'真机t4':>9} {'真机加速':>9} "
          f"{'离线加速':>9} {'偏差':>7} {'判定'}")

    os.makedirs(OUTDIR, exist_ok=True)
    for name, n in probes().items():
        if name in done:
            continue
        try:
            ts = {t: measure(kind, name, n, t) for t in THREADS}
            t1, t4 = ts[min(THREADS)], ts[max(THREADS)]
            real = t1 / t4 if t4 else float("nan")
            o = off.get(name, {})
            osp = o.get("speedup")
            dev = (real - osp) if osp else None
            verdict = "缩放" if real >= 1.3 else "不缩放"
            row = {"name": name, "n": n, "threads": THREADS, "t_ms": ts,
                   "t1_ms": round(t1, 2), "t4_ms": round(t4, 2), "speedup": round(real, 3),
                   "offline_speedup": osp, "dev": (round(dev, 3) if dev is not None else None)}
            done[name] = row
            json.dump(list(done.values()), open(OUT, "w"), indent=2)   # 增量落盘
            print(f"{name:16} {n:8} {t1:9.2f} {t4:9.2f} {real:9.2f} "
                  f"{(osp if osp else float('nan')):9.2f} {(dev if dev is not None else float('nan')):7.2f} {verdict}")
        except Exception as e:
            print(f"{name:16} FAIL: {str(e)[:90]}")

    # 汇总
    rows = list(done.values())
    if rows:
        both = [r for r in rows if r.get("offline_speedup")]
        agree = sum(1 for r in both if (r["speedup"] >= 1.3) == (r["offline_speedup"] >= 1.3))
        print(f"\n真机缩放判定（≥1.3）：{sum(1 for r in rows if r['speedup'] >= 1.3)}/{len(rows)}")
        if both:
            print(f"真机 vs 离线 判定一致：{agree}/{len(both)}")
    print("写盘:", OUT)
    if CLEANUP:
        cleanup_lists()


if __name__ == "__main__":
    main()
