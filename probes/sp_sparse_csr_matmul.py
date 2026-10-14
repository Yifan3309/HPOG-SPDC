"""自动生成探针（gen_probes.py）。"""
import numpy as np
from scipy import sparse
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    m=max(1000, n//100)
    A=sparse.random(m, m, density=2e-4, random_state=0, format="csr")
    t0=time(); C=A @ A
    return {"latency": time()-t0}
