"""LAPACK 家族：np.linalg.qr。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    A = np.random.default_rng(0).random((n, n))
    t0 = time(); q, r = np.linalg.qr(A)
    return {"latency": time() - t0, "sum": float(q[0, 0])}
