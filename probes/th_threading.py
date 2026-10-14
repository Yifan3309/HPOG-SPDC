"""探针：多线程跑纯 Python（受 GIL，预期不缩放）。"""
import threading
from time import time


def _work(k, out, i):
    s = 0
    for j in range(k):
        s += j * j
    out[i] = s


def main(event):
    n = int(event["n"])
    out = [0] * 4
    ts = [threading.Thread(target=_work, args=(n, out, i)) for i in range(4)]
    t0 = time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return {"latency": time() - t0, "sum": sum(out)}
