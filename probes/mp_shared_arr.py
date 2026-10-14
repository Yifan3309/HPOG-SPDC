"""自动生成探针（gen_probes.py）。"""
import numpy as np
from multiprocessing import Pool
from time import time
def _w(x):
    return float(np.sum(np.sqrt(x)))
def main(event):
    n=int(event["n"]); arr=np.random.default_rng(0).random(n//100)
    t0=time()
    with Pool(4) as p: r=p.map(_w, [arr]*4)
    return {"latency": time()-t0}
