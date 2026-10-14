"""multiprocessing 家族：分块 + 归约。"""
from multiprocessing import Pool
from time import time


def _chunk(k):
    s = 0
    for i in range(k):
        s += i * i
    return s


def main(event):
    n = int(event["n"])
    t0 = time()
    with Pool(4) as p:
        parts = p.map(_chunk, [n // 4] * 4)
    return {"latency": time() - t0, "sum": sum(parts)}
