"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random((n,n)); b=rng.random(n)
    t0=time(); C=np.linalg.lstsq(A, b, rcond=None)
    return {"latency": time()-t0}
