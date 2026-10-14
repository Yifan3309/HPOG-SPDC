"""探针：numpy 排序（单线程，预期不缩放）。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    A = np.random.default_rng(0).random((n, n))
    t0 = time()
    C = np.sort(A, axis=0)
    return {"latency": time() - t0, "sum": float(C[0, 0])}
