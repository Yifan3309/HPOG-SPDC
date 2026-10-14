"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random(n); q=rng.random(n//2)
    t0=time(); C=np.bincount((A*100).astype(int))
    return {"latency": time()-t0}
