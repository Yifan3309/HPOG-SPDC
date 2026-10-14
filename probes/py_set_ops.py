"""自动生成探针（gen_probes.py）。"""
from time import time
def main(event):
    n=int(event["n"])//10
    t0=time(); a=set(range(n)); b=set(range(n//2, n+n//2)); c=a & b
    return {"latency": time()-t0}
