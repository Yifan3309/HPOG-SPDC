"""自动生成探针（gen_probes.py）。"""
from threading import Thread
from time import time
def _w(k, out, i):
    s=0
    for j in range(k): s+=j*j
    out[i]=s
def main(event):
    n=int(event["n"])//10
    out=[0]*4
    t0=time()
    ts=[Thread(target=_w, args=(n,out,i)) for i in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    return {"latency": time()-t0}
