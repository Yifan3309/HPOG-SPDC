"""XFBench 单函数适配器：把 XFBench 的 `user_function(SerWOObject)` 跑起来（stub 掉框架）。

用法（在容器内）：
  python /work/code/drivers/xfbench_adapter.py <function_dir> <sample> [reps]
  reps>1 时：先 warmup 1 次（丢弃，含模型加载），再跑 reps 次，报各次耗时与中位数。
  （CNN 类函数的 workload 由 reps 控制；图像类函数也可用 sample=small/medium/large 控大小。）

XFBench 函数依赖 `python.src.utils.classes.commons.serwo_objects.SerWOObject`，
本适配器注入一个最小 stub（get_body/get_metadata/get_objects/get_basepath），
并用函数自带的 `samples/<sample>/input/input.json` 作为输入。
"""
import glob
import importlib.util
import json
import os
import resource
import sys
import time
import types


def _install_stub(basepath):
    """注入最小 SerWOObject stub（含父包），使 `from python.src... import SerWOObject` 可用。"""
    class SerWOObject:
        def __init__(self, body=None, metadata=None, objects=None, basepath=basepath):
            self._body = body
            self._metadata = metadata or {}
            self._objects = objects or []
            self._basepath = basepath

        def get_body(self):
            return self._body

        def get_metadata(self):
            return self._metadata

        def get_objects(self):
            return self._objects

        def get_basepath(self):
            return self._basepath

    parts = ["python", "src", "utils", "classes", "commons"]
    for i in range(len(parts)):
        name = ".".join(parts[: i + 1])
        m = types.ModuleType(name)
        m.__path__ = []
        sys.modules[name] = m
        if i > 0:
            setattr(sys.modules[".".join(parts[:i])], parts[i], m)
    leaf = types.ModuleType("python.src.utils.classes.commons.serwo_objects")
    leaf.SerWOObject = SerWOObject
    sys.modules["python.src.utils.classes.commons.serwo_objects"] = leaf
    setattr(sys.modules["python.src.utils.classes.commons"], "serwo_objects", leaf)
    return SerWOObject


def main():
    func_dir, sample = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    func_dir = os.path.abspath(func_dir).rstrip("/") + "/"
    os.chdir(func_dir)
    if sample == "auto":                      # 只有一个人工样本时自动选
        cands = sorted(os.listdir(f"{func_dir}samples")) if os.path.isdir(f"{func_dir}samples") else []
        if not cands:
            raise SystemExit(f"no samples under {func_dir}samples")
        sample = cands[0]
    SerWOObject = _install_stub(func_dir)

    py = next(f for f in sorted(os.listdir(func_dir))
              if f.endswith(".py") and not f.startswith("__"))
    spec = importlib.util.spec_from_file_location("xfb_func", os.path.join(func_dir, py))
    mod = importlib.util.module_from_spec(spec)
    _t_imp0 = time.perf_counter()
    spec.loader.exec_module(mod)
    import_ms = (time.perf_counter() - _t_imp0) * 1000

    # 输入加载：XFBench 有两种约定
    #   单输入函数 → samples/<s>/input/input.json，经 body 传入
    #   聚合类函数（aggregate_*）→ 多个 input*.json，经 **objects 列表** 传入
    indir = f"{func_dir}samples/{sample}/input"
    cands = sorted(glob.glob(os.path.join(indir, "input*.json")))
    if not cands:
        raise SystemExit(f"no input*.json under {indir}")
    payloads = [json.load(open(c)) for c in cands]
    # 有些样本把 body 包在 `_body` 里（如 text/TextSort1），这里解包
    payloads = [p["_body"] if isinstance(p, dict) and "_body" in p else p for p in payloads]

    def _make_obj():
        if len(payloads) == 1:
            return SerWOObject(body=payloads[0])
        return SerWOObject(objects=[SerWOObject(body=p) for p in payloads])

    def once():
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        out = mod.user_function(_make_obj())
        wall = (time.perf_counter() - t0) * 1000
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        return wall, {
            "user_ms": (r1.ru_utime - r0.ru_utime) * 1000,
            "sys_ms": (r1.ru_stime - r0.ru_stime) * 1000,
            "maxrss_kb": r1.ru_maxrss,
            "ctx_sw": r1.ru_nvcsw - r0.ru_nvcsw + (r1.ru_nivcsw - r0.ru_nivcsw),
        }, out

    warmup = max(1, int(os.environ.get("XFB_WARMUP", "2")))
    _dt0, _m0, out = once()     # warmup（含 onnx session / 模型加载）
    for _ in range(warmup - 1):
        once()
    ts, ms = [], []
    for _ in range(max(1, reps)):
        dt, mt, out = once()
        ts.append(dt); ms.append(mt)
    med = sorted(ts)[len(ts) // 2]
    mt = {k: sorted(m[k] for m in ms)[len(ms) // 2] for k in ms[0]}
    body = out.get_body() if hasattr(out, "get_body") else out
    print(json.dumps({
        "wall_ms": round(med, 3), "wall_all": [round(v, 3) for v in ts],
        "warmup_ms": round(_dt0, 1), "reps": reps,
        "user_ms": round(mt["user_ms"], 3), "sys_ms": round(mt["sys_ms"], 3),
        "maxrss_kb": mt["maxrss_kb"], "ctx_sw": mt["ctx_sw"],
        "func": py, "sample": sample, "n_inputs": len(payloads),
        "import_ms": round(import_ms, 2),
        "out_keys": list(body.keys())[:6] if isinstance(body, dict) else type(body).__name__,
    }))


if __name__ == "__main__":
    main()
