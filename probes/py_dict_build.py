"""自动生成探针（gen_probes.py）。"""
from time import time
def main(event):
    n=int(event["n"])
    t0=time(); d={}
    for i in range(n): d[i%1000]=i
    return {"latency": time()-t0}
