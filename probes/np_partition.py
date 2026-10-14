"""SORT 家族：np.partition。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    A = np.random.default_rng(0).random((n, n))
    t0 = time(); C = np.partition(A, n // 2, axis=0)
    return {"latency": time() - t0, "sum": float(C[0, 0])}
