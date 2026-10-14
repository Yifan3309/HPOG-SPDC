"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random((n,n)); b=rng.random(n)
    t0=time(); C=np.linalg.cholesky(A @ A.T + np.eye(n))
    return {"latency": time()-t0}
