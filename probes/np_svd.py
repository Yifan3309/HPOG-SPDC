"""探针：numpy SVD（LAPACK，预期大 n 缩放）。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    A = np.random.default_rng(0).random((n, n))
    t0 = time()
    U, S, Vt = np.linalg.svd(A)
    return {"latency": time() - t0, "sum": float(S[0])}
