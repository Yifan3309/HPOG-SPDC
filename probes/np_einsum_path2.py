"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random((n,n)); B=rng.random((n,n))
    t0=time()
    if "np.einsum_path".endswith("path"):
        C=np.einsum_path("ij,jk->ik", A, B, optimize=True)
    else:
        C=np.einsum_path("ij,jk->ik", A, B, optimize=True)
    return {"latency": time()-t0}
