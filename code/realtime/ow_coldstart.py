#!/usr/bin/env python3
"""真机冷启动：OpenWhisk 的 **initTime** vs 离线 **import_ms**。

关键坑（踩过，务必保留这条注释）
--------------------------------
**`wsk action delete` + 同名 `update` 不会真正冷启动** —— invoker 的容器池会把容器
复用，activation list 里那条会被标成 `warm`，`initTime` 注解也就不出现
（`initTime` 是**冷启动专有**注解，热启动不生成）。
⇒ 必须为每次冷测使用**全新的 action 名**。

方法
----
对每个函数、每个重复：用一个唯一 action 名 create → invoke（必然冷启动）
→ 从激活记录读 `initTime` → 删除该 action。
冷/热由 `wsk activation list` 的 Kind 列可直接核验。

对照
----
`results/realtime/import_ms.json`（离线模块导入耗时，Docker 内测）。

用法
----
    python3 code/realtime/ow_coldstart.py                    # 默认 6 个函数
    N_MEAS=3 PROBES=np_dot,py_loop python3 code/realtime/ow_coldstart.py
    DRY=1 python3 code/realtime/ow_coldstart.py              # 只看计划

输出：results/realtime/ow_coldstart.json（增量落盘，失败行会被重测）
"""
import json
import os
import random
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import owbench as O  # noqa: E402

ROOT = O.ROOT
OUTDIR = os.path.join(ROOT, "results", "realtime")
OUT = os.path.join(OUTDIR, "ow_coldstart.json")
OFFLINE = os.path.join(OUTDIR, "import_ms.json")

N_MEAS = int(os.environ.get("N_MEAS", "3"))
MEM = int(os.environ.get("MEM", "512"))
SPACING = float(os.environ.get("SPACING", "1.1"))     # standalone 限 60 次/分钟
RESUME = int(os.environ.get("RESUME", "1"))
DRY = int(os.environ.get("DRY", "0"))

# 按离线 import_ms 跨度挑的六个（0.09ms → 108ms，约 1000×）
DEFAULT_PROBES = {
    "py_loop": 100, "py_sort": 1000, "th_multiproc": 1000,
    "np_sort": 100, "np_dot": 100, "np_argsort": 100,
}


def rec_from_invoke(out):
    """`invoke --blocking` 的输出 = 一行 "ok: invoked ..." + 完整 activation JSON。

    ⚠️ 不要改用 `activation get`：紧跟 invoke 时激活常尚未入库，会报 "does not exist"。
    """
    b = (out or "").find("{")
    if b < 0:
        return None
    try:
        return json.loads(out[b:])
    except Exception:
        return None


def cold_init_once(base, kind, n):
    """唯一名新建 → 冷启动调用 → 返回 (initTime_ms, waitTime_ms, kind列)。"""
    act = f"{base}__c{random.randrange(10**8):08d}"
    path = os.path.join(O.FUNCS, f"{base}.py")
    rc, out, err = O.wsk(["action", "create", act, path, "--kind", kind,
                          "--memory", str(MEM)], timeout=180)
    if rc != 0:
        raise RuntimeError(f"create 失败: {(err or out)[:80]}")
    try:
        rc, out, err = O.wsk(["action", "invoke", "--blocking", act,
                              "-p", "n", str(n)], timeout=600)
        if rc != 0:
            raise RuntimeError(f"invoke 失败: {(err or out)[:80]}")
        rec = rec_from_invoke(out)
        if not rec:
            raise RuntimeError("invoke 输出里没有 activation JSON")
        ann = {a.get("key"): a.get("value") for a in (rec.get("annotations") or [])}
        init = ann.get("initTime")
        if init is None:
            raise RuntimeError("该次激活没有 initTime（说明不是冷启动）")
        return float(init), ann.get("waitTime"), rec.get("activationId")
    finally:
        O.wsk(["action", "delete", act])          # 清理，避免堆一堆 action


def load_offline():
    if not os.path.exists(OFFLINE):
        return {}
    return {r["name"]: r.get("import_ms") for r in json.load(open(OFFLINE))}


def load_done():
    """已完成 = 有 init_ms 的行；失败行会被重测。"""
    if RESUME and os.path.exists(OUT):
        try:
            return {r["name"]: r for r in json.load(open(OUT)) if r.get("init_ms") is not None}
        except Exception:
            pass
    return {}


def main():
    probes = {}
    if os.environ.get("PROBES"):
        for nm in os.environ["PROBES"].split(","):
            nm = nm.strip()
            if nm:
                probes[nm] = DEFAULT_PROBES.get(nm, 100)
    else:
        probes = dict(DEFAULT_PROBES)

    off, done = load_offline(), load_done()
    todo = {k: v for k, v in probes.items() if k not in done}
    print(f"真机冷启动（唯一 action 名 ⇒ 保证 cold）：{len(todo)} 个待测"
          f"（已完成 {len(done)}）｜MEM={MEM} N={N_MEAS} SPACING={SPACING}s")
    if DRY:
        for k, v in todo.items():
            print(f"  [dry] {k:16} n={v:>7}  离线 import_ms={off.get(k, '—')}")
        return 0

    kind = O.detect_kind()
    print(f"runtime = {kind}\n")
    print(f"{'name':16} {'n':>7} {'真机 initTime(ms)':>17} {'离线 import(ms)':>15} {'倍数':>7}")
    for name, n in todo.items():
        vals, waits = [], []
        for _ in range(N_MEAS):
            try:
                init, wait, _aid = cold_init_once(name, kind, n)
                vals.append(init)
                if wait is not None:
                    waits.append(float(wait))
            except Exception as e:
                print(f"{name:16}  ERROR {str(e)[:70]}")
            time.sleep(SPACING)
        if vals:
            med = st.median(vals)
            o = off.get(name)
            ratio = (med / o) if (o and o > 0) else None
            done[name] = dict(name=name, n=n, init_ms=round(med, 1), n_meas=len(vals),
                              init_all=[round(v, 1) for v in vals],
                              wait_ms=(round(st.median(waits), 1) if waits else None),
                              offline_import_ms=o, ratio=round(ratio, 2) if ratio else None)
            print(f"{name:16} {n:>7} {med:>17.1f} {str(o):>15} "
                  f"{('%.2f' % ratio) if ratio else '—':>7}")
        else:
            done[name] = dict(name=name, n=n, offline_import_ms=off.get(name),
                              error="全部重复都没拿到 initTime")
        os.makedirs(OUTDIR, exist_ok=True)
        json.dump(list(done.values()), open(OUT, "w"), indent=2, ensure_ascii=False)

    rows = [r for r in done.values() if r.get("ratio")]
    if rows:
        rs = sorted(r["ratio"] for r in rows)
        print(f"\n可对照 {len(rows)} 个：真机/离线 中位 {st.median(rs):.2f}，"
              f"范围 {rs[0]:.2f}–{rs[-1]:.2f}")
        print("读法：比值稳定 ⇒ import_ms 是 init 的有效代理；分散 ⇒ 真机有 import 之外的分量。")
    print(f"写盘: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
