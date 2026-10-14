"""自动生成探针（gen_probes.py）。"""
import numpy as np
from scipy.linalg import blas
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=np.asfortranarray(rng.random((n,n))); B=np.asfortranarray(rng.random((n,n)))
    t0=time(); blas.dgemm(1.0, A, B)
    return {"latency": time()-t0}
