"""GEMM/求解家族：np.linalg.solve。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    rng = np.random.default_rng(0)
    A = rng.random((n, n)); b = rng.random(n)
    t0 = time(); x = np.linalg.solve(A, b)
    return {"latency": time() - t0, "sum": float(x[0])}
