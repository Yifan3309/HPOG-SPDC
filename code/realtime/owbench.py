"""真机核验（本地 OpenWhisk）：把探针/工作流步骤部署为 action，测真机延迟。

前提：本地 OpenWhisk 已起，`~/.wskprops` 指向它（默认 http://172.17.0.1:3233 + standalone key）。

子命令：
  probe                      连通性 + python runtime 探测 + 试跑一次
  deploy <kind>              把工作流用到的 15 个探针部署成 action
  calib <name> <mems> <n>    对单函数扫内存档（memory 是 OW 的 CPU/内存旋钮），报真机延迟
  run <workflow> <mem> <reps> 顺序跑一条工作流的所有步骤，报 per-step 与端到端

例：
  python3 analysis/realtime/owbench.py probe
  python3 analysis/realtime/owbench.py calib np_dot 256,512,1024,2048 500
  python3 analysis/realtime/owbench.py run S1_numeric 512 5
"""
import json
import os
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))      # serverless_exp/
FUNCS = os.path.join(ROOT, "probes")                        # 自造探针在本仓库
OUTDIR = os.path.join(ROOT, "results", "realtime")

WORKFLOWS = {
    "S1_numeric": [("np_dot", 500), ("np_einsum", 500), ("np_sort", 1000)],
    "S2_mixed": [("np_matmul", 500), ("np_fft", 1000), ("py_sort", 500_000)],
    "S3_flat": [("np_einsum", 500), ("np_rfft", 1000), ("th_queue", 500_000)],
    "S4_lapack": [("np_svd", 300), ("np_linalg_solve", 500), ("np_argsort", 1000)],
    "S5_deep": [("np_tensordot", 500), ("np_qr", 500), ("np_fft1d", 1000), ("py_loop", 1000)],
}

PY_KINDS = ["python:3.12", "python:3.11", "python:3.10", "python:3.9", "python:3.7", "python:3"]


def wsk(args, timeout=300):
    p = subprocess.run(["wsk"] + args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def ping():
    rc, out, err = wsk(["action", "list"], timeout=30)
    if rc != 0:
        raise SystemExit(f"连不上 OpenWhisk:\n{err or out}\n（先启动 OpenWhisk 并暴露 3233）")
    print("[ok] 连上 OpenWhisk，action list 返回", len(out.splitlines()), "行")
    return out


def detect_kind():
    for k in PY_KINDS:
        probe = f"__kindtest_{k.replace(':', '_')}"
        wsk(["action", "delete", probe], timeout=60)   # 清残留，避免 create 报"已存在"
        rc, out, err = wsk(["action", "create", probe,
                            os.path.join(FUNCS, "np_dot.py"), "--kind", k, "--memory", "256"],
                           timeout=120)
        if rc == 0:
            wsk(["action", "delete", probe], timeout=60)
            print(f"[ok] python runtime = {k}")
            return k
        print(f"  kind {k} 不可用: {(err or out)[:120]}")
    raise SystemExit("没有可用的 python runtime")


def deploy(name, kind, memory, path=None):
    path = path or os.path.join(FUNCS, f"{name}.py")
    rc, out, err = wsk(["action", "update", name, path, "--kind", kind,
                        "--memory", str(memory)], timeout=180)
    if rc != 0:
        raise RuntimeError(f"deploy {name}@{memory} 失败: {err or out}")
    return name


def invoke(name, params, reps=1):
    """返回 (client_wall_ms 中位, function 自报 latency_ms 中位)。"""
    walls, selfs = [], []
    for _ in range(reps):
        args = ["action", "invoke", name, "--blocking", "--result"]
        for k, v in params.items():
            args += ["--param", str(k), str(v)]
        t0 = time.perf_counter()
        rc, out, err = wsk(args, timeout=600)
        wall = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            raise RuntimeError(f"invoke {name} 失败: {err or out}")
        res = json.loads(out) if out else {}
        walls.append(wall)
        if isinstance(res.get("latency"), (int, float)):
            selfs.append(float(res["latency"]) * 1000.0)
    return st.median(walls), (st.median(selfs) if selfs else float("nan"))


def cmd_probe():
    ping()
    kind = detect_kind()
    deploy("np_dot", kind, 512)
    w, s = invoke("np_dot", {"n": 500}, reps=1)
    print(f"[ok] np_dot 真机：client_wall={w:.1f} ms  自报={s:.1f} ms  kind={kind}")


def cmd_deploy(kind):
    ping()
    names = sorted({f for wf in WORKFLOWS.values() for f, _ in wf})
    for nm in names:
        deploy(nm, kind, 512)
        print(f"  deployed {nm}")
    print(f"[ok] {len(names)} 个探针已部署（kind={kind}）")


def cmd_calib(name, mems, n, reps=3):
    ping()
    kind = detect_kind()
    rows = []
    print(f"{'mem(MB)':>8} {'client_wall':>12} {'self_ms':>10}")
    for m in mems:
        deploy(name, kind, m)
        w, s = invoke(name, {"n": n}, reps=reps)
        rows.append({"name": name, "mem": m, "n": n, "wall_ms": round(w, 1), "self_ms": round(s, 1)})
        print(f"{m:8} {w:12.1f} {s:10.1f}")
    os.makedirs(OUTDIR, exist_ok=True)
    fp = os.path.join(OUTDIR, f"calib_{name}.json")
    json.dump(rows, open(fp, "w"), indent=2)
    print("写盘:", fp)


def cmd_run(workflow, mem, reps=3):
    ping()
    kind = detect_kind()
    steps = WORKFLOWS[workflow]
    total_walls, rows = [], []
    print(f"{'step':16} {'n':>9} {'wall_ms':>10} {'self_ms':>10}")
    for name, n in steps:
        deploy(name, kind, mem)
        w, s = invoke(name, {"n": n}, reps=reps)
        rows.append({"step": name, "n": n, "mem": mem, "wall_ms": round(w, 1), "self_ms": round(s, 1)})
        total_walls.append(w)
        print(f"{name:16} {n:9} {w:10.1f} {s:10.1f}")
    print(f"\n端到端（client 墙钟之和）= {sum(total_walls):.1f} ms  （{len(steps)} 步, mem={mem}）")
    fp = os.path.join(OUTDIR, f"run_{workflow}_m{mem}.json")
    json.dump({"workflow": workflow, "mem": mem, "e2e_wall_ms": round(sum(total_walls), 1),
               "steps": rows}, open(fp, "w"), indent=2)
    print("写盘:", fp)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "probe":
        cmd_probe()
    elif a[0] == "deploy":
        cmd_deploy(a[1] if len(a) > 1 else "python:3")
    elif a[0] == "calib":
        cmd_calib(a[1], [int(x) for x in a[2].split(",")], int(a[3]), int(a[4]) if len(a) > 4 else 3)
    elif a[0] == "run":
        cmd_run(a[1], int(a[2]), int(a[3]) if len(a) > 3 else 3)
    else:
        raise SystemExit(__doc__)
