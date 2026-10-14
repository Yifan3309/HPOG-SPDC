"""资源采集版 driver2：mock boto3 -> 本地 dataset，再调用函数，**同时采资源**。
用法: python driver_res2.py <module> <entry> <event_json> [extra_syspath]
"""
import importlib.util
import io
import json
import os
import resource
import shutil
import sys
import time

DATASET = os.environ.get("FB_DATASET", "/work/corpora/functionbench/dataset")


def _compat_shims():
    """补回**已被上游移除的标准别名**，不改动任何函数计算逻辑。

    `sklearn.externals.joblib` 在 sklearn ≥0.24 被移除，但 FunctionBench 的
    `model_training` 仍 `from sklearn.externals import joblib`。这里把真 joblib 挂回去，
    等价于旧版 sklearn 的转发，函数本身一行未改。
    （同类兼容问题若在首跑中出现，会以 ERROR 行显式暴露，不会静默跳过。）
    """
    try:
        import joblib
        import sklearn.externals as _se
        if not hasattr(_se, "joblib"):
            _se.joblib = joblib
    except Exception:
        pass


_compat_shims()


def resolve(key):
    base = os.path.basename(str(key))
    for root, _dirs, files in os.walk(DATASET):
        if base in files:
            return os.path.join(root, base)
    raise FileNotFoundError(f"dataset file for key={key!r} not found")


class _Body(io.BytesIO):
    def read(self, *a):
        return super().read(*a)


class FakeS3:
    def download_file(self, bucket, key, path, *a, **k):
        shutil.copyfile(resolve(key), path)

    def get_object(self, Bucket=None, Key=None, **k):
        with open(resolve(Key), "rb") as f:
            return {"Body": _Body(f.read())}

    def upload_file(self, *a, **k):
        return None

    def put_object(self, *a, **k):
        return None


def install_mocks():
    import types
    fake = types.ModuleType("boto3")
    fake.client = lambda *a, **k: FakeS3()
    fake.resource = lambda *a, **k: FakeS3()
    sys.modules["boto3"] = fake
    try:
        import joblib
        ext = types.ModuleType("sklearn.externals")
        ext.joblib = joblib
        sys.modules.setdefault("sklearn.externals", ext)
        sys.modules.setdefault("sklearn.externals.joblib", joblib)
    except Exception:
        pass


def main():
    path, entry, event = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    if len(sys.argv) > 4 and sys.argv[4]:
        sys.path.insert(0, sys.argv[4])
    install_mocks()
    spec = importlib.util.spec_from_file_location("res2mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["res2mod"] = mod
    spec.loader.exec_module(mod)
    fn = getattr(mod, entry)
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.perf_counter()
    res = fn(event)
    t1 = time.perf_counter()
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    self_ms = None
    try:
        if isinstance(res, dict):
            lat = res.get("latencies") or {}
            if "function_execution" in lat:
                self_ms = float(lat["function_execution"]) * 1000.0
    except Exception:
        pass
    print(json.dumps({"wall_ms": (t1 - t0) * 1000.0, "self_ms": self_ms,
                      "user_ms": (r1.ru_utime - r0.ru_utime) * 1000.0,
                      "sys_ms": (r1.ru_stime - r0.ru_stime) * 1000.0,
                      "maxrss_kb": r1.ru_maxrss,
                      "ctx_sw": (r1.ru_nvcsw - r0.ru_nvcsw) + (r1.ru_nivcsw - r0.ru_nivcsw)}))


if __name__ == "__main__":
    main()
