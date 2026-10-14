"""纯 Python 家族：列表排序。"""
import random
from time import time


def main(event):
    n = int(event["n"])
    rng = random.Random(0)
    a = [rng.random() for _ in range(n)]
    t0 = time()
    a.sort()
    return {"latency": time() - t0, "n": n}
