"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random(n); K=rng.random(101)
    t0=time(); C=np.where(A > 0.5, A, -A)
    return {"latency": time()-t0}
