"""LAPACK 家族：np.linalg.eig。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    A = np.random.default_rng(0).random((n, n))
    t0 = time(); w, v = np.linalg.eig(A)
    return {"latency": time() - t0, "sum": float(abs(w[0]))}
