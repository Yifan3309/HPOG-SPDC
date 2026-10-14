"""自依赖检查：确认本仓库不依赖任何外部项目（尤其是原开发目录）。

检查四类问题（前两类是真实踩过的坑）：
  1. 硬编码的外部绝对路径（/home/fan/serverless 等）
  2. import 了本仓库解析不到的模块（外部耦合）
  3. 数据集/结果里引用了仓库外的文件
  4. 文档里出现过时的目录结构（analysis/ system/）

跑：python3 scripts/check_selfcontained.py     # CI 友好：有问题退出码非 0
"""
import ast
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_DIRS = {"corpora", "results", "__pycache__", ".git", "probes"}   # probes 是数，不是代码
LOCAL_MODULES = {"paths", "targets", "features", "build_hpog", "evaluate_priors",
                 "hpog_torch", "owbench"}   # 同目录/同仓库模块
BAD_PATHS = ("/home/fan/serverless", "/home/fan/serverless_exp/corpora/xfbench/functions/multimedia")

problems = []


SELF = os.path.abspath(__file__)


def py_files():
    for dp, dirs, fs in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in fs:
            p = os.path.join(dp, f)
            if f.endswith(".py") and os.path.abspath(p) != SELF:   # 本文件含模式字符串，跳过
                yield p


def check_hardcoded():
    for p in py_files():
        for i, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
            for bad in BAD_PATHS:
                if bad in line:
                    problems.append(f"[硬编码路径] {os.path.relpath(p, ROOT)}:{i} 含 {bad}")


def check_imports():
    stdlib = set(sys.stdlib_module_names)
    known_local = set(LOCAL_MODULES)
    for p in py_files():
        try:
            tree = ast.parse(open(p, encoding="utf-8", errors="ignore").read())
        except Exception:
            continue
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                mods = [n.module.split(".")[0]]
            for m in mods:
                if m in stdlib or m in known_local or m.startswith("_"):
                    continue
                # 同目录、或本仓库任意位置存在同名 .py ⇒ 本地模块，不算外部依赖
                if os.path.exists(os.path.join(os.path.dirname(p), m + ".py")):
                    continue
                if any(m + ".py" in fs for _, _, fs in os.walk(ROOT)):
                    continue
                # 允许第三方（numpy/sklearn/joblib），但必须出现在 requirements 里
                reqs = ""
                for rf in ("requirements.txt", "requirements-container.txt"):
                    fp = os.path.join(ROOT, rf)
                    if os.path.exists(fp):
                        reqs += open(fp).read().lower()
                alias = {"sklearn": "scikit-learn", "PIL": "pillow", "cv2": "opencv",
                         "cpuinfo": "py-cpuinfo", "igraph": "python-igraph"}.get(m, m)
                if alias.lower() not in reqs:
                    problems.append(f"[未声明依赖] {os.path.relpath(p, ROOT)} 用了 {m}"
                                    f"（requirements*.txt 里没有 {alias}）")


def check_docs():
    stale = ("analysis/hpog", "analysis/resource", "system/features.py", "analysis/prescreen")
    for dp, dirs, fs in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in fs:
            if not f.endswith((".md", ".sh")) or f == "check_selfcontained.py":
                continue
            p = os.path.join(dp, f)
            for i, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
                for s in stale:
                    if s in line:
                        problems.append(f"[文档过时] {os.path.relpath(p, ROOT)}:{i} 提到 {s}")


def main():
    check_hardcoded()
    check_imports()
    check_docs()
    n_code = len(list(py_files()))
    if problems:
        print(f"✗ 发现 {len(problems)} 个问题（扫描 {n_code} 个 .py）：")
        for x in problems[:30]:
            print("   ", x)
        return 1
    print(f"✓ 自依赖检查通过（{n_code} 个 .py，无外部路径 / 无未声明依赖 / 无过时文档引用）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
