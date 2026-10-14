"""自动生成探针（gen_probes.py）。"""
from multiprocessing import Pool
from time import time
def _w(a,b):
    s=0
    for i in range(a): s+=i*b
    return s
def main(event):
    n=int(event["n"])//1000
    t0=time()
    with Pool(4) as p: r=p.starmap(_w, [(n,2)]*4)
    return {"latency": time()-t0}
