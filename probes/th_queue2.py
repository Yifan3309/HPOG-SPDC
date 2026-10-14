"""自动生成探针（gen_probes.py）。"""
import queue
from time import time
def main(event):
    n=int(event["n"])//10
    q=queue.Queue()
    t0=time()
    for i in range(n): q.put(i)
    while not q.empty(): q.get()
    return {"latency": time()-t0}
