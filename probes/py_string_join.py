"""自动生成探针（gen_probes.py）。"""
from time import time
def main(event):
    n=int(event["n"])
    t0=time(); s="-".join(str(i) for i in range(n))
    return {"latency": time()-t0}
