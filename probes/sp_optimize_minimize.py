"""自动生成探针（gen_probes.py）。"""
import numpy as np
from scipy.optimize import minimize
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random((n,n))
    def f(x): return float(x @ (A @ x))
    t0=time(); minimize(f, rng.random(n))
    return {"latency": time()-t0}
