"""serverless_exp 的路径约定 —— 所有脚本统一引用，禁止硬编码绝对路径。

    <ROOT>/code/...      代码
    <ROOT>/corpora/...   第三方语料（由 scripts/fetch_corpora.sh 拉取，不入库）
    <ROOT>/results/raw/  原始测量输出
    <ROOT>/dataset/      数据集制品
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
CORPORA = os.path.join(ROOT, "corpora")
RESULTS = os.path.join(ROOT, "results", "raw")
DATASET = os.path.join(ROOT, "dataset")

# 语料子目录（与 fetch_corpora.sh 保持一致）
XF = os.path.join(CORPORA, "xfbench", "functions")
SB = os.path.join(CORPORA, "sebs", "benchmarks")
FB = os.path.join(CORPORA, "functionbench")

for _d in (CORPORA, RESULTS, DATASET):
    os.makedirs(_d, exist_ok=True)
