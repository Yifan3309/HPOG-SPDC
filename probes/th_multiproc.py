"""探针：多进程（绕开 GIL，预期缩放）。"""
from multiprocessing import Pool
from time import time


def _work(k):
    s = 0
    for i in range(k):
        s += i * i
    return s


def main(event):
    n = int(event["n"])
    t0 = time()
    with Pool(4) as p:
        r = p.map(_work, [n] * 4)
    return {"latency": time() - t0, "sum": sum(r)}
