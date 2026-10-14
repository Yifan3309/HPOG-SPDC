"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    a=rng.random(n); b=rng.random(n)
    t0=time(); C=np.outer(a, b)
    return {"latency": time()-t0}
