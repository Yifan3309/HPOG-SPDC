"""标定契约的构建与加载（ENV_SPEC §2）。

原则（RESEARCH_DIRECTION §2.9）：标定服从设计。env 只读 `dataset/calib/profiles.json`；
本模块负责从仓库现有测量（MANIFEST / opsweep / import_ms / alpha 表）自动汇总生成 v1，
并落盘 provenance。数据缺口按 docs/ENV_SPEC.md §6 补测后重建，不改设计。
"""

import hashlib
import json
import math
import os
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))  # serverless_exp/

CALIB_DIR = os.path.join(ROOT, "dataset", "calib")
CALIB_PATH = os.path.join(CALIB_DIR, "profiles.json")

# 仓库内测量制品（只读消费，provenance 记入生成文件）
_MANIFEST = os.path.join(ROOT, "dataset", "MANIFEST.json")
_OPSWEEP_FILES = [
    os.path.join(ROOT, "results", "raw", "opsweep_native_run2.jsonl"),
    os.path.join(ROOT, "results", "raw", "opsweep_native_partial.jsonl"),
    os.path.join(ROOT, "results", "raw", "opsweep.jsonl"),
]
_IMPORT_MS = os.path.join(ROOT, "results", "realtime", "import_ms.json")
_IMPORT_MS_PUBLIC = os.path.join(ROOT, "results", "realtime", "import_ms_public.json")
_ALPHA_FILE = "/home/fan/serverless/analysis/resource/results/ops_alpha_corrected.preview.json"

# op 桶位 → 名义规模（xfb 类的输入档；res 类用数值 n，直接取 op 值）
_OP_N = {"small": 64, "medium": 512, "large": 4096}

# 代表性函数池（v1 gate 用 5 个；覆盖"核敏感 × n 敏感"四种组合，选型依据见注释）
REPRESENTATIVE_POOL = [
    "fb_matmul",                    # 双敏感：spd4 随 n 上升(1.8→3.4×) + 超线性 n 增长 —— n 歧义性最强
    "xfb_multimedia_resnet",        # 吃核不吃 n：spd4≈3.5–5.6×，t 随 n 平 —— 核轴价值
    "fb_face_detection",            # 吃核不吃 n + 重负载(≈6s)：timeout/成本压力
    "xfb_text_encrypt",             # 吃 n 不吃核：spd≈1，n 超线性(1.3→26s) + large 档 rss>1GB —— mem/OOM 压力
    "sebs_110_dynamic_html",        # 轻量 web 类：核不敏感 + n 线性 —— 代表 sebs 语料
]

_CORPUS_INIT_FALLBACK = {"xfbench": 150.0, "functionbench": 200.0, "sebs": 400.0, "probe": 100.0}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_alpha() -> Dict[str, float]:
    """实测增长指数（历史分析制品；缺省 1.0，缺口进补测清单）。"""
    try:
        with open(_ALPHA_FILE) as f:
            rows = json.load(f)
        return {r["name"]: float(r["alpha_cpu"]) for r in rows if r.get("alpha_cpu")}
    except Exception:
        return {}


def _load_import_ms() -> Dict[str, float]:
    """离线 init 代理：probe 层旧文件 + 公开层新扫描合并（后者同名单覆盖前者）。"""
    out: Dict[str, float] = {}
    for path in (_IMPORT_MS, _IMPORT_MS_PUBLIC):
        try:
            with open(path) as f:
                rows = json.load(f)
            for r in rows:
                if not r.get("error") and r.get("import_ms") is not None:
                    out[r["name"]] = float(r["import_ms"])
        except Exception:
            continue
    return out


def _load_opsweep() -> Dict[str, Dict[str, dict]]:
    """name -> {op_key: {t1,t2,t4,rss1,rss4,n,corpus,backend,source}}。

    口径纪律（RESEARCH_DIRECTION §2 / docs/PROTOCOL.md）：**只收 docker(cpuset) 后端行**。
    native(taskset) 行缺 backend 字段或 backend!="docker"，一律排除，留作对照不进契约。
    两类工作点都收：
      - xfb 类 op_kind="bucket"：small/medium/large 输入档，n 取名义值 _OP_N
      - res 类 op_kind="n"：数值 n（几何梯度，工作点信息更细）
    """
    out: Dict[str, Dict[str, dict]] = {}
    for path in _OPSWEEP_FILES:
        if not os.path.exists(path):
            continue
        src = os.path.basename(path)
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "error" in r or "t1_ms" not in r:
                    continue
                if r.get("backend") != "docker":     # 口径单一：cpuset(docker) only
                    continue
                kind, op = r.get("op_kind"), r.get("op")
                if kind == "bucket" and op in _OP_N:
                    n = _OP_N[op]
                elif kind == "n" and isinstance(op, (int, float)) and op > 0:
                    n = float(op)
                else:
                    continue
                key = f"{kind}:{op}"
                slot = out.setdefault(r["name"], {})
                slot[key] = {                          # 同名同桶多 session 取最新（后写覆盖）
                    "n": n,
                    "op_kind": kind,
                    "t1_ms": float(r["t1_ms"]),
                    "t2_ms": float(r["t2_ms"]) if r.get("t2_ms") else None,
                    "t4_ms": float(r["t4_ms"]),
                    "rss1_mb": float(r.get("rss1_mb") or 0.0),
                    "rss4_mb": float(r.get("rss4_mb") or 0.0),
                    "corpus": r.get("corpus", "unknown"),
                    "backend": r.get("backend"),
                    "source": src,
                }
    return out


def _fit_alpha(xs: List[float], ys: List[float]) -> Optional[float]:
    """最小二乘 log-log 斜率（n^alpha 增长指数）；点不足或退化返回 None。"""
    pairs = [(math.log(x), math.log(y)) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pairs) < 2:
        return None
    mx = sum(p[0] for p in pairs) / len(pairs)
    my = sum(p[1] for p in pairs) / len(pairs)
    den = sum((p[0] - mx) ** 2 for p in pairs)
    if den <= 1e-12:
        return None
    num = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    return round(num / den, 3)


def build_profiles_if_missing(force: bool = False) -> str:
    """汇总生成 v1 标定契约文件；已存在且未 force 则跳过。返回文件路径。"""
    if os.path.exists(CALIB_PATH) and not force:
        return CALIB_PATH

    alpha = _load_alpha()
    import_ms = _load_import_ms()
    sweep = _load_opsweep()

    functions: List[dict] = []
    backends_seen = set()
    for name, ops in sorted(sweep.items()):
        entries = []
        for key, d in sorted(ops.items(), key=lambda kv: kv[1]["n"]):
            backends_seen.add(d["backend"])
            n = d["n"]
            spd4 = d["t1_ms"] / d["t4_ms"] if d["t4_ms"] > 0 else 1.0
            # t2：实测优先（t2 档补测后自动生效），缺失时 Amdahl 对数插值
            if d.get("t2_ms"):
                t2 = d["t2_ms"]
            else:
                spd2 = 1.0 + (spd4 - 1.0) * (1.0 / 2.0)
                t2 = round(d["t1_ms"] / spd2, 3) if spd4 > 1.001 else None
            entries.append({
                "op": key.split(":", 1)[1],
                "n": n,
                "t1_ms": round(d["t1_ms"], 3),
                "t2_ms": round(t2, 3) if t2 else None,
                "t4_ms": round(d["t4_ms"], 3),
                "rss1_mb": round(d["rss1_mb"], 2) or None,
                "rss4_mb": round(d["rss4_mb"], 2) or None,
            })
        if len(entries) < 2:
            continue  # 至少两个工作点才有 n 歧义
        if max(e["t1_ms"] for e in entries) < 1.0:
            continue  # 全程亚毫秒 = 计时噪声主导（低信号），与 MANIFEST low_signal 纪律一致
        # alpha：res 类（真实数值 n）从实测点最小二乘拟合；xfb 类（名义档位 n）不可外推 → 保持历史/缺省
        real_n = {d.get("op_kind") for d in ops.values()} == {"n"}
        a_time = _fit_alpha([e["n"] for e in entries], [e["t1_ms"] for e in entries]) if real_n else None
        a_mem = _fit_alpha([e["n"] for e in entries], [e["rss4_mb"] for e in entries]) if real_n else None
        for e in entries:
            e["alpha_time"] = a_time if a_time is not None else alpha.get(name, 1.0)
            e["alpha_mem"] = a_mem if a_mem is not None else 1.0
        corpus = entries and ops[list(ops)[0]]["corpus"]
        functions.append({
            "name": name,
            "corpus": corpus,
            "init_ms": import_ms.get(name) or _CORPUS_INIT_FALLBACK.get(corpus, 200.0),
            "init_source": "measured" if name in import_ms else "corpus_fallback",
            "ops": entries,
            "backend": "docker-cpuset",
            "sources": sorted({d["source"] for d in ops.values()}),
            "protocol": "cpuset+v1",
        })
    assert backends_seen <= {"docker"}, f"口径污染: {backends_seen - {'docker'}}"

    # v1 gate 只用代表性 5 函数（全量数据保留在 opsweep jsonl，扩池只改此列表）
    pool = {n for n in REPRESENTATIVE_POOL}
    missing = pool - {f["name"] for f in functions}
    assert not missing, f"代表性池缺函数（需补测或修正名字）: {missing}"
    functions = [f for f in functions if f["name"] in pool]

    os.makedirs(CALIB_DIR, exist_ok=True)
    doc = {
        "version": "v1",
        "generated_by": "code/faasenv/profiles.py",
        "protocol_note": "单一口径：backend=docker(cpuset) only；native(taskset) 行不进契约",
        "sources": {p: _sha256(p) for p in _OPSWEEP_FILES if os.path.exists(p)},
        "functions": functions,
    }
    with open(CALIB_PATH, "w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    return CALIB_PATH


def load_profiles(path: str = None) -> List[dict]:
    path = path or build_profiles_if_missing()
    with open(path) as f:
        return json.load(f)["functions"]


def corpus_init_fallback(corpus: str) -> float:
    return _CORPUS_INIT_FALLBACK.get(corpus, 200.0)
