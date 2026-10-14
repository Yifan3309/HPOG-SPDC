"""基准目标清单 —— 全项目的**单一真相源**。

四类目标（`corpus` 字段，供论文分层报告）：

    xfbench       公开 · 自动发现（函数目录里有 samples/ 才算）
    functionbench 公开 · 白名单（事件形状各异）
    sebs          公开 · 白名单（多数需网络/外部 DB，仅列可跑者）
    probe         自造合成微基准（**辅助层，主结论不用**）

未入选的公开语料不是"忘了"，而是不满足 `docs/SELECTION.md` 的入选条件。
"""
import json
import os

from paths import CORPORA, ROOT, XF, SB

# 驱动（容器内路径；ROOT 挂载到 /work）
D_RES = "/work/code/drivers/driver_res.py"        # 通用：wall/user/sys/maxrss/ctx_sw
D_RES2 = "/work/code/drivers/driver_res2.py"      # S3 mock（FunctionBench 重函数）
D_XFB = "/work/code/drivers/xfbench_adapter.py"   # XFBench（stub SerWOObject）
D_SEBS = "/work/code/drivers/driver_sebs.py"      # SeBS（本地 storage 桩）

FB = "functionbench/openwhisk/cpu-memory"

# 各语料的历史工作点（来自本项目的既有测量，保证与既有口径可比）
FB_N = {
    "fb_chameleon": 400, "fb_face_detection": 2, "fb_float_operation": 10_000_000,
    "fb_image_processing": 2, "fb_linpack": 1000, "fb_matmul": 1500,
    "fb_model_training": 10, "fb_pyaes": 500, "fb_video_processing": 10,
}
SB_N = {
    "sebs_pagerank": 6000, "sebs_mst": 6000, "sebs_bfs": 8000,
    "sebs_110_dynamic_html": 300_000, "sebs_010_sleep": 1,
    "sebs_210_thumbnailer": 1, "sebs_311_compression": 1,
}

EV = lambda **k: {"input_bucket": "b", "output_bucket": "o", "endpoint_url": "http://x",
                  "aws_access_key_id": "a", "aws_secret_access_key": "s", "metadata": {}, **k}


class T:
    """一个基准目标。`build_args(cpus, reps)` 返回驱动之后的命令行参数。"""
    __slots__ = ("name", "corpus", "path", "entry", "n", "driver", "kind", "_ev", "_extra", "_sample")

    def __init__(self, name, corpus, path, entry, n, driver, kind, ev=None, extra=None, sample=None):
        self.name, self.corpus, self.path, self.entry, self.n = name, corpus, path, entry, n
        self.driver, self.kind = driver, kind
        self._ev, self._extra, self._sample = ev, extra, sample

    def path_for(self, container=True):
        """容器后端用 /work/...；原生后端用宿主真实路径。"""
        return self.path.replace(ROOT, "/work") if container else self.path

    def build_args(self, cpus, reps, event_file=None, container=True):
        p = self.path_for(container)
        if self.kind == "res":
            ev = self._ev(self.n) if callable(self._ev) else self._ev
            a = [p, self.entry, json.dumps(ev)]
        elif self.kind == "xfb":
            a = [p, self._sample, str(reps)]
        elif self.kind == "sebs":
            a = [p, event_file]
        else:
            raise ValueError(self.kind)
        if self._extra:                      # 可能是 /work/... 或宿主路径
            a.append(self._extra if container else self._extra.replace("/work", ROOT, 1))
        return a


def _pick_sample(d):
    have = [x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x))]
    for pref in ("medium", "small", "large"):
        if pref in have:
            return pref
    rest = [h for h in sorted(have) if h != "output"]
    return rest[0] if rest else None


def xfbench_targets():
    out = []
    if not os.path.isdir(XF):
        return out
    for cat in sorted(os.listdir(XF)):
        cdir = os.path.join(XF, cat)
        if not os.path.isdir(cdir):
            continue
        for fn in sorted(os.listdir(cdir)):
            d = os.path.join(cdir, fn)
            if not os.path.isdir(os.path.join(d, "samples")):
                continue
            # 必须有可导入的入口文件（TextFileData1 这类只有 samples/ 的目录要排除）
            if not any(f.endswith(".py") and not f.startswith("__")
                       for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))):
                continue
            samp = _pick_sample(os.path.join(d, "samples"))
            if samp:
                out.append(T(f"xfb_{cat}_{fn}", "xfbench", d, "user_function", 1,
                             D_XFB, "xfb", sample=samp))
    return out


def functionbench_targets():
    F = [
        ("fb_matmul", "matmul/function.py", "main",
         lambda n: ({"n": n, "metadata": {}}, D_RES, None, "res")),
        ("fb_linpack", "linpack/function.py", "main",
         lambda n: ({"n": n, "metadata": {}}, D_RES, None, "res")),
        ("fb_float_operation", "float_operation/function.py", "main",
         lambda n: ({"n": n, "metadata": {}}, D_RES, None, "res")),
        ("fb_pyaes", "pyaes/function.py", "main",
         lambda n: ({"length_of_message": 1000, "num_of_iterations": n, "metadata": {}}, D_RES, None, "res")),
        ("fb_chameleon", "chameleon/function.py", "main",
         lambda n: ({"num_of_rows": n, "num_of_cols": n, "metadata": {}}, D_RES, None, "res")),
        ("fb_video_processing", "video_processing/function.py", "main",
         lambda n: (EV(object_key="clip_1s.mp4" if n <= 1 else "clip_3s.mp4"), D_RES2, None, "res")),
        ("fb_face_detection", "model_serving/ml_video_face_detection/function.py", "main",
         lambda n: (EV(object_key="clip_1s.mp4", model_object_key="haarcascade_frontalface_default.xml",
                       model_bucket="b"), D_RES2, None, "res")),
        ("fb_image_processing", "image_processing/function.py", "main",
         lambda n: (EV(object_key="animal-dog.jpg"), D_RES2,
                    "/work/corpora/functionbench/openwhisk/cpu-memory/image_processing", "res")),
        ("fb_model_training", "model_training/function.py", "main",
         lambda n: (EV(dataset_object_key="reviews10mb.csv", model_object_key="lr_model.pk",
                       model_bucket="o", dataset_bucket="b"), D_RES2, None, "res")),
    ]
    out = []
    for name, rel, entry, spec in F:
        # ev 必须是**真正依赖 n** 的函数：之前写成固定 dict 的 lambda，
        # 导致标定改了 n 但事件仍是 n=1，函数根本没干活（全部记录作废）。
        _, drv, extra, kind = spec(1)
        out.append(T(name, "functionbench", os.path.join(CORPORA, FB, rel), entry,
                     FB_N.get(name, 1),
                     drv, kind, ev=(lambda sp: (lambda n: sp(n)[0]))(spec), extra=extra))
    return out


def sebs_targets():
    S = [
        ("sebs_pagerank", "500.scientific/501.graph-pagerank/python/function.py",
         lambda n: {"size": n, "seed": 1}, D_RES, "res"),
        ("sebs_mst", "500.scientific/502.graph-mst/python/function.py",
         lambda n: {"size": n, "seed": 1}, D_RES, "res"),
        ("sebs_bfs", "500.scientific/503.graph-bfs/python/function.py",
         lambda n: {"size": n, "seed": 1}, D_RES, "res"),
        ("sebs_110_dynamic_html", "100.webapps/110.dynamic-html/python/function.py",
         lambda n: {"username": "u", "random_len": n}, D_RES, "res"),
        ("sebs_010_sleep", "000.microbenchmarks/010.sleep/python/function.py",
         lambda n: {"sleep": 0.5}, D_RES, "res"),
        ("sebs_210_thumbnailer", "200.multimedia/210.thumbnailer/python/function.py",
         lambda n: {"bucket": {"bucket": "b", "input": "in", "output": "out"},
                    "object": {"key": "img.png", "width": 200, "height": 200}}, D_SEBS, "sebs"),
        ("sebs_311_compression", "300.utilities/311.compression/python/function.py",
         lambda n: {"bucket": {"bucket": "b", "input": "in", "output": "out"},
                    "object": {"key": "dir1"}}, D_SEBS, "sebs"),
    ]
    return [T(n, "sebs", os.path.join(SB, rel), "handler", SB_N.get(n, 1), drv, kind, ev=ev)
            for n, rel, ev, drv, kind in S]


def probe_targets():
    out = []
    pd = os.path.join(ROOT, "probes")
    sp = os.path.join(pd, "probe_sizes.json")
    sizes = json.load(open(sp)) if os.path.exists(sp) else {}
    if not os.path.isdir(pd):
        return out
    for f in sorted(os.listdir(pd)):
        if not f.endswith(".py") or f == "__init__.py":
            continue
        name = f[:-3]
        v = sizes.get(name)
        n = (max(v) if isinstance(v, list) else int(v)) if v else 1000   # 新探针是 [lo,hi]，老探针是单值
        out.append(T(name, "probe", os.path.join(pd, f), "main", n, D_RES, "res",
                     ev=(lambda n: {"n": n})))     # 必须随 n 变（标定要改它）
    return out


def all_targets():
    return xfbench_targets() + functionbench_targets() + sebs_targets() + probe_targets()


if __name__ == "__main__":
    import collections
    ts = all_targets()
    print("目标总数:", len(ts), dict(collections.Counter(t.corpus for t in ts)))
    for t in ts[:3] + ts[-2:]:
        print(f"  [{t.corpus}] {t.name} n={t.n} args={t.build_args(1, 1, '/tmp/e.json')[:2]}")
