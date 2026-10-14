"""探针：纯 Python 双重循环（单线程，预期不缩放）。"""
from time import time


def main(event):
    n = int(event["n"])
    t0 = time()
    s = 0
    for i in range(n):
        for j in range(n):
            s += i * j
    return {"latency": time() - t0, "sum": s}
