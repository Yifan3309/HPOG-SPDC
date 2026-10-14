"""自动生成探针（gen_probes.py）。"""
import bisect, random
from time import time
def main(event):
    n=int(event["n"])//10
    r=random.Random(0); a=sorted(r.random() for _ in range(n)); q=[r.random() for _ in range(n)]
    t0=time()
    for x in q: bisect.bisect_left(a, x)
    return {"latency": time()-t0}
