"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random((n,n)); B=rng.random((n,n))
    t0=time(); C=np.inner(A, B)
    return {"latency": time()-t0, "sum": float(np.asarray(C).ravel()[0])}
