"""自动生成探针（gen_probes.py）。"""
import hashlib
from time import time
def main(event):
    n=int(event["n"])
    data=b"x"*n
    t0=time(); h=hashlib.md5(data).hexdigest()
    return {"latency": time()-t0}
