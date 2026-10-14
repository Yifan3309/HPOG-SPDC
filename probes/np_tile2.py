"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random((n//1000, 1000))
    t0=time(); C=np.tile(A, 4)
    return {"latency": time()-t0}
