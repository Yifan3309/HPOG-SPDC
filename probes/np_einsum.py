"""探针：numpy einsum（预期大 n 缩放）。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    rng = np.random.default_rng(0)
    A = rng.random((n, n))
    B = rng.random((n, n))
    t0 = time()
    C = np.einsum("ij,jk->ik", A, B)
    return {"latency": time() - t0, "sum": float(C[0, 0])}
