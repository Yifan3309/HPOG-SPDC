"""GEMM 家族：np.matmul（函数形式）。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    rng = np.random.default_rng(0)
    A = rng.random((n, n)); B = rng.random((n, n))
    t0 = time(); C = np.matmul(A, B)
    return {"latency": time() - t0, "sum": float(C[0, 0])}
