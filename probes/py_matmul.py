"""纯 Python 家族：三重循环矩阵乘。"""
from time import time


def main(event):
    n = int(event["n"])
    A = [[1.0] * n for _ in range(n)]
    B = [[2.0] * n for _ in range(n)]
    t0 = time()
    s = 0.0
    for i in range(n):
        Ai = A[i]
        for k in range(n):
            a = Ai[k]
            Bk = B[k]
            for j in range(n):
                s += a * Bk[j]
    return {"latency": time() - t0, "sum": s}
