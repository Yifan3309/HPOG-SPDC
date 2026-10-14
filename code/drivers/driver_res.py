"""容器内驱动：调用函数，除了墙钟，还采集**资源族**特征（仿 ASE'26 的 resource family）。

输出一行 JSON：
  wall_ms, self_ms(函数自报), user_ms, sys_ms, maxrss_kb, io_read_bytes, io_write_bytes, ctx_sw
用法: python driver_res.py <module> <entry> <params_json>
"""
import importlib.util
import json
import os
import resource
import sys
import time


def _io():
    try:
        d = {}
        for line in open("/proc/self/io"):
            k, v = line.split(":")
            d[k.strip()] = int(v)
        return d.get("read_bytes", 0), d.get("write_bytes", 0)
    except Exception:
        return 0, 0


def load(path):
    d = os.path.dirname(os.path.abspath(path))
    if d not in sys.path:
        sys.path.insert(0, d)
    name = os.path.splitext(os.path.basename(path))[0]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    path, entry, params = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    _ti = time.perf_counter()
    mod = load(path)
    import_ms = (time.perf_counter() - _ti) * 1000.0   # 模块级初始化成本（= 冷启动主分量代理）
    fn = getattr(mod, entry)

    r0 = resource.getrusage(resource.RUSAGE_SELF)
    i0 = _io()
    t0 = time.perf_counter()
    res = fn(params)
    t1 = time.perf_counter()
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    i1 = _io()

    self_ms = None
    try:
        if isinstance(res, dict) and isinstance(res.get("latency"), (int, float)):
            self_ms = float(res["latency"]) * 1000.0
        elif isinstance(res, dict) and isinstance(res.get("result"), (int, float)):
            self_ms = float(res["result"]) * 1000.0
    except Exception:
        pass

    out = {
        "import_ms": import_ms,
        "wall_ms": (t1 - t0) * 1000.0,
        "self_ms": self_ms,
        "user_ms": (r1.ru_utime - r0.ru_utime) * 1000.0,
        "sys_ms": (r1.ru_stime - r0.ru_stime) * 1000.0,
        "maxrss_kb": r1.ru_maxrss,
        "io_read_bytes": max(0, i1[0] - i0[0]),
        "io_write_bytes": max(0, i1[1] - i0[1]),
        "ctx_sw": (r1.ru_nvcsw - r0.ru_nvcsw) + (r1.ru_nivcsw - r0.ru_nivcsw),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
