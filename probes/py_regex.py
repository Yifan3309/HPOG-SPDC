"""自动生成探针（gen_probes.py）。"""
import re
from time import time
def main(event):
    n=int(event["n"])//10
    s="ab12cd34"*n
    pat=re.compile(r"[a-z]+([0-9]+)")
    t0=time(); r=pat.findall(s)
    return {"latency": time()-t0}
