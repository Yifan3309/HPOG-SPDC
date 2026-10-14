"""SeBS 驱动：用本地文件系统冒充 SeBS 的 storage（minio），并完整测量资源族。

SeBS 函数写 `from . import storage`，由部署包提供该模块。这里把步骤挂到包 `sebs_pkg` 下，
注入一个本地版 storage，并把 bucket/blob 映射到 `<SEBS_DATA>/<bucket>/<blob>`。

用法：SEBS_DATA=<数据根> python driver_sebs.py <function.py> <event.json> [reps]

输出（最后一行 JSON，与 driver_res.py 对齐）：
  wall_ms / user_ms / sys_ms / maxrss_kb / ctx_sw / import_ms / reps
"""
import importlib.util
import json
import os
import resource
import shutil
import sys
import time
import types

PACKAGE = "sebs_pkg"
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1


def _root():
    return os.environ.get("SEBS_DATA", "/work/corpora/sebs/benchmarks-data")


def _local(root, bucket, blob):
    return os.path.join(root, bucket, blob)


def install_storage_stub():
    """注入 sebs_pkg.storage：对象存储 → 本地文件系统。"""
    pkg = types.ModuleType(PACKAGE)
    pkg.__path__ = []

    class _Client:
        def __init__(self, root):
            self.root = root

        def download(self, bucket, blob, filepath):
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            shutil.copy(_local(self.root, bucket, blob), filepath)

        def download_directory(self, bucket, prefix, path):
            base = _local(self.root, bucket, prefix)
            for dp, _, fns in os.walk(base):
                for fn in fns:
                    src = os.path.join(dp, fn)
                    dst = os.path.join(path, os.path.relpath(src, base))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy(src, dst)

        def download_stream(self, bucket, blob):
            # SeBS 约定：返回**原始 bytes**（调用方自己包 BytesIO，
            # 如 210.thumbnailer 的 `Image.open(io.BytesIO(image_bytes))`）
            with open(_local(self.root, bucket, blob), "rb") as fh:
                return fh.read()

        def upload(self, bucket, blob, filepath, unique_name=True):
            dst = _local(self.root, bucket, blob)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(filepath, dst)
            return blob

        def upload_stream(self, bucket, blob, data):
            dst = _local(self.root, bucket, blob)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as fh:
                fh.write(data.getbuffer() if hasattr(data, "getbuffer") else data)
            return blob

        def list_directory(self, bucket, prefix):
            base = _local(self.root, bucket, prefix)
            out = []
            for dp, _, fns in os.walk(base):
                out += [os.path.relpath(os.path.join(dp, f), base) for f in fns]
            return out

    storage_mod = types.ModuleType(f"{PACKAGE}.storage")
    storage_mod.storage = types.SimpleNamespace(get_instance=lambda: _Client(_root()))
    pkg.storage = storage_mod
    sys.modules[PACKAGE] = pkg
    sys.modules[f"{PACKAGE}.storage"] = storage_mod


def load_step(fpath):
    modname = os.path.splitext(os.path.basename(fpath))[0]
    full = f"{PACKAGE}.{modname}"
    spec = importlib.util.spec_from_file_location(full, fpath)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = PACKAGE
    sys.modules[full] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    fpath, evfile = sys.argv[1], sys.argv[2]
    install_storage_stub()
    t_imp0 = time.perf_counter()
    mod = load_step(os.path.abspath(fpath))
    import_ms = (time.perf_counter() - t_imp0) * 1000.0
    event = json.load(open(evfile))

    def once():
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t0 = time.perf_counter()
        mod.handler(event)
        wall = (time.perf_counter() - t0) * 1000.0
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        return wall, {
            "user_ms": (r1.ru_utime - r0.ru_utime) * 1000.0,
            "sys_ms": (r1.ru_stime - r0.ru_stime) * 1000.0,
            "maxrss_kb": r1.ru_maxrss,
            "ctx_sw": (r1.ru_nvcsw - r0.ru_nvcsw) + (r1.ru_nivcsw - r0.ru_nivcsw),
        }

    once()                                   # warmup（丢弃）
    walls, mets = [], []
    for _ in range(max(1, REPS)):
        w, m = once()
        walls.append(w)
        mets.append(m)
    med = lambda xs: sorted(xs)[len(xs) // 2]
    out = {k: med([m[k] for m in mets]) for k in mets[0]}
    out["wall_ms"] = med(walls)
    out["reps"] = REPS
    out["import_ms"] = round(import_ms, 2)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}))


if __name__ == "__main__":
    main()
