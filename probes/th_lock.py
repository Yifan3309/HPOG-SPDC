"""自动生成探针（gen_probes.py）。"""
from threading import Lock
from time import time
def main(event):
    n=int(event["n"])
    lk=Lock(); acc=0
    t0=time()
    for i in range(n):
        with lk: acc+=i
    return {"latency": time()-t0}
