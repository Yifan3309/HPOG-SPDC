"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    if "np_fft2d"=="np_fft2d":
        m=int(n**0.5); A=rng.random((m,m))
    else:
        A=rng.random(n)
    t0=time(); C=np.fft.fft2(A)
    return {"latency": time()-t0}
