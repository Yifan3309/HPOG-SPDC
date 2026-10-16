"""统一测量入口：对全部基准目标采 (core, mem) 两轴标签。

一条命令跑完所有语料；支持 **test-retest**（同函数多轮独立测量 → 标签翻转率）。

协议（与 docs/PROTOCOL.md 一致）：
    cpuset 0   + 钉线程 1  → t1, rss1
    cpuset 0-3 + 钉线程 4  → t4, rss4
    core = t1/t4 ≥ 1.3      mem = max(rss1, rss4) ≥ 128 MB

产出：`results/raw/measurements.jsonl`（**逐条追加**，可断点续跑；一行 = 一次配置测量）

用法：
    python3 code/measure/run_all.py --dry-run                 # 只看命令
    python3 code/measure/run_all.py --list                    # 看目标
    REPS=3 python3 code/measure/run_all.py                    # 全量
    REP=3 python3 code/measure/run_all.py --session 2         # test-retest 第 2 轮
    python3 code/measure/run_all.py --selftest                # 自检（无 docker）
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from paths import ROOT, RESULTS                      # noqa: E402
from targets import all_targets                      # noqa: E402

IMAGE = os.environ.get("IMAGE", "sc-probe:base")
MASK = {1: "0", 2: "0-1", 4: "0-3"}
TIMEOUT = int(os.environ.get("TIMEOUT", "900"))
OUT = os.path.join(RESULTS, "measurements.jsonl")
EVENTS = os.path.join(RESULTS, "events")
MIN_SIGNAL_MS = float(os.environ.get("MIN_SIGNAL_MS", "20"))
CAL_MAX = int(os.environ.get("CAL_MAX", "6"))    # 标定最大轮数（×3 递增，最多 ×729）
MAXWALL = float(os.environ.get("MAXWALL", "10000"))   # 标定上限：超过就不再升

DOCKER_ENV = dict(os.environ, DOCKER_CONFIG=os.environ.get("DOCKER_CONFIG", "/tmp/dockercfg"))
DRY = False

# 测量后端：docker（默认，cgroup cpuset）| native（taskset 绑核，无容器隔离）
BACKEND = os.environ.get("BACKEND", "docker")
PYEXE = os.environ.get("PY", sys.executable)
SEBS_DATA = os.path.join(ROOT, "corpora", "sebs", "benchmarks-data")


def thread_env(cpus):
    return dict(os.environ, OMP_NUM_THREADS=str(cpus), OPENBLAS_NUM_THREADS=str(cpus),
                MKL_NUM_THREADS=str(cpus), ORT_NUM_THREADS=str(cpus))


def native_cmd(t, cpus, reps, evfile):
    """原生后端：taskset 绑核替代 cpuset。

    与容器后端的差异（必须写进论文协议章节）：
      - taskset 只设 CPU 亲和性；cgroup cpuset 还限制 NUMA 内存节点
      - 无容器隔离（共享宿主文件系统/网络命名空间）
      - **指标定义完全相同**：同一批 driver、同样钉线程、同样取 maxrss/wall
    因为数据集是**全量重测**，只要全程统一用本后端，内部即自洽。
    """
    drv = t.driver.replace("/work", ROOT, 1)
    args = t.build_args(cpus, reps, evfile, container=False)
    return ["taskset", "-c", MASK[cpus], PYEXE, drv, *args]


def docker_cmd(t, cpus, reps, evfile):
    return ["docker", "run", "--rm", "--network", "none", f"--cpuset-cpus={MASK[cpus]}",
            "-e", f"OMP_NUM_THREADS={cpus}", "-e", f"OPENBLAS_NUM_THREADS={cpus}",
            "-e", f"MKL_NUM_THREADS={cpus}", "-e", f"ORT_NUM_THREADS={cpus}",
            "-e", f"SEBS_DATA=/work/corpora/sebs/benchmarks-data",
            "-v", f"{ROOT}:/work", "-w", "/work", IMAGE,
            "python", t.driver, *t.build_args(cpus, reps, evfile)]


def measure(t, cpus, reps, session, evfile):
    if BACKEND == "native":
        cmd = native_cmd(t, cpus, reps, evfile)
        env = thread_env(cpus)
        env["SEBS_DATA"] = SEBS_DATA
    else:
        cmd = docker_cmd(t, cpus, reps, evfile)
        env = DOCKER_ENV
    if DRY:
        print("   ", " ".join(cmd))
        return dict(wall_ms=1000.0, user_ms=900.0, sys_ms=50.0, maxrss_kb=65536, ctx_sw=1)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=env)
    lines = [l for l in p.stdout.strip().splitlines() if l.strip().startswith("{")]
    if not lines:
        raise RuntimeError((p.stderr.strip() or "no output")[-150:])
    d = json.loads(lines[-1])
    return d


def to_container(path):
    """宿主路径 → 容器内路径（ROOT 挂载到 /work）。"""
    return path.replace(ROOT, "/work", 1) if path else path


def write_event(t):
    """SeBS 类需要把 event 落成文件供驱动读取。返回**容器内**路径。"""
    os.makedirs(EVENTS, exist_ok=True)
    p = os.path.join(EVENTS, f"{t.name}.json")
    ev = t._ev(t.n) if callable(t._ev) else t._ev
    json.dump(ev, open(p, "w"))
    return p if BACKEND == "native" else to_container(p)


def load_done():
    """已完成的 (name, cpus, session) 集合 —— 断点续跑。"""
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not r.get("error"):
                done.add((r["name"], r["cpus"], r.get("session", 1)))
    return done


def append(rec):
    if DRY:
        return
    with open(OUT, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def selftest():
    ok = True
    def chk(l, g, w):
        nonlocal ok
        good = g == w; ok = ok and good
        print(f"  [{'PASS' if good else 'FAIL'}] {l}: got={g} want={w}")
    ts = all_targets()
    print(f"目标发现: {len(ts)} 个")
    chk("四类语料均在", set(t.corpus for t in ts) >= {"functionbench", "sebs", "probe"}, True)
    if ts:
        t = [x for x in ts if x.corpus == "functionbench"][0]
        chk("res 类 args 长度=3", len(t.build_args(1, 1)), 3)
        a = t.build_args(1, 1)
        chk("event 可解析", isinstance(json.loads(a[2]), dict), True)
    print(f"\n{'全部通过' if ok else '有失败项'}")
    return 0 if ok else 1


def main():
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--corpus", default=None, help="只跑某一类：xfbench/sebs/functionbench/probe")
    ap.add_argument("--only", nargs="*", default=None, help="只跑指定函数名")
    ap.add_argument("--session", type=int, default=int(os.environ.get("SESSION", "1")),
                    help="test-retest 轮次（同一函数多轮 → 标签翻转率）")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    DRY = a.dry_run

    reps = int(os.environ.get("REPS", "3"))
    ts = all_targets()
    if a.corpus:
        ts = [t for t in ts if t.corpus == a.corpus]
    if a.only:
        ts = [t for t in ts if t.name in set(a.only)]
    if a.list:
        import collections
        print(f"{len(ts)} 个目标：{dict(collections.Counter(t.corpus for t in ts))}")
        for t in ts:
            print(f"  [{t.corpus:13}] {t.name:32} n={t.n}")
        return 0

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    done = set() if (a.force or DRY) else load_done()
    if BACKEND == "native":
        print(f"session={a.session} reps={reps} **后端=native（taskset 绑核，无容器）** "
              f"目标={len(ts)} 已完成={len(done)}")
    else:
        print(f"session={a.session} reps={reps} 后端=docker image={IMAGE} "
              f"目标={len(ts)} 已完成={len(done)}")
    print(f"{'name':34} {'cpus':>4} {'wall_ms':>10} {'rss_mb':>8} {'低信号':>6} 耗时")
    for t in ts:
        evfile = write_event(t) if (t.kind == "sebs" and not DRY) else \
                 (to_container(os.path.join(EVENTS, f"{t.name}.json")) if t.kind == "sebs" else None)
        n_designed = t.n
        # ---- 先测 1 vCPU；若 t@1 太短（信噪比差），升 n 重测（两配置必须同一 n）----
        r1 = None
        for attempt in range(CAL_MAX):
            if (t.name, 1, a.session) in done and attempt == 0 and not a.force:
                break
            t0 = time.time()
            try:
                r1 = measure(t, 1, reps, a.session, evfile)
            except Exception as e:
                print(f"{t.name:34} {1:>4}  ERROR {str(e)[:60]}")
                append(dict(name=t.name, corpus=t.corpus, cpus=1, session=a.session,
                            error=str(e)[:200], backend=BACKEND))
                r1 = None
                break
            w = r1.get("wall_ms", 0)
            if w >= MIN_SIGNAL_MS or w > MAXWALL:    # 够长，或已经太慢 → 停止标定
                break
            if t.kind == "xfb":
                # XFBench 没有 n，靠**换样本档**标定：small → medium → large
                order = ["small", "medium", "large"]
                cur = t._sample
                if cur in order and order.index(cur) < len(order) - 1:
                    t._sample = order[order.index(cur) + 1]
                else:
                    break
            else:
                t.n = int(t.n * 3)                  # 升 n 标定
            if attempt == CAL_MAX - 1:
                break
        if r1 is None:
            continue
        if t.n != n_designed:
            print(f"{t.name:34}        （升 n 标定 {n_designed} → {t.n}）")
        # ---- 再测 4 vCPU（**同一个 n**）----
        r4 = None
        if (t.name, 4, a.session) not in done or a.force:
            try:
                r4 = measure(t, 4, reps, a.session, evfile)
            except Exception as e:
                print(f"{t.name:34} {4:>4}  ERROR {str(e)[:60]}")
                append(dict(name=t.name, corpus=t.corpus, cpus=4, session=a.session,
                            error=str(e)[:200], backend=BACKEND))
                r4 = None
        for cpus, d in ((1, r1), (4, r4)):
            if d is None or ((t.name, cpus, a.session) in done and not a.force):
                continue
            rss = d.get("maxrss_kb", 0) / 1024.0
            rec = dict(name=t.name, corpus=t.corpus, path=os.path.relpath(t.path, ROOT),
                       entry=t.entry, kind=t.kind, n=t.n, n_designed=n_designed,
                       cpus=cpus, session=a.session, reps=reps, backend=BACKEND,
                       wall_ms=d.get("wall_ms"), user_ms=d.get("user_ms"), sys_ms=d.get("sys_ms"),
                       maxrss_kb=d.get("maxrss_kb"), ctx_sw=d.get("ctx_sw"),
                       import_ms=d.get("import_ms"),
                       low_signal=bool(d.get("wall_ms", 0) < MIN_SIGNAL_MS))
            append(rec)
            print(f"{t.name:34} {cpus:>4} {d.get('wall_ms',0):>10.1f} {rss:>8.1f} "
                  f"{str(rec['low_signal']):>6}")
    print("\n（dry-run，未写盘）" if DRY else "\n写盘: " + OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
