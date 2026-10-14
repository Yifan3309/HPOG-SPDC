"""自动生成探针（gen_probes.py）。"""
from multiprocessing import Pool
from time import time
def _w(k):
    s=0
    for i in range(k): s+=i*i
    return s
def main(event):
    n=int(event["n"])//1000
    t0=time()
    with Pool(4) as p: r=list(p.imap(_w, [n]*4))
    return {"latency": time()-t0}
