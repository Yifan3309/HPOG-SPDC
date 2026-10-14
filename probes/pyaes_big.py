"""自动生成探针（gen_probes.py）。"""
import pyaes
from time import time
KEY=b"6368616e676520746869732070617373"
def main(event):
    n=int(event["n"])
    pt=(b"a"*16)*(n//64)
    t0=time()
    aes=pyaes.AESModeOfOperationCTR(KEY, counter=pyaes.Counter(initial_value=0))
    c=aes.encrypt(pt)
    return {"latency": time()-t0}
