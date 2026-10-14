"""自动生成探针（gen_probes.py）。"""
from time import time
import sys
sys.setrecursionlimit(100000)
def fib(k):
    return k if k < 2 else fib(k-1)+fib(k-2)
def main(event):
    n=int(event["n"])
    k=30 if n > 0 else 1
    t0=time(); [fib(k) for _ in range(9)]
    return {"latency": time()-t0}
