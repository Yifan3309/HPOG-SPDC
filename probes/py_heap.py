"""自动生成探针（gen_probes.py）。"""
import heapq
from time import time
def main(event):
    n=int(event["n"])//10
    import random as rnd
    r=rnd.Random(0); h=[r.random() for _ in range(n)]
    t0=time(); heapq.heapify(h)
    return {"latency": time()-t0}
