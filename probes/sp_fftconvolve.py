"""自动生成探针（gen_probes.py）。"""
import numpy as np
from scipy.signal import fftconvolve
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    A=rng.random(n); K=rng.random(201)
    t0=time(); C=fftconvolve(A, K, mode="same")
    return {"latency": time()-t0}
