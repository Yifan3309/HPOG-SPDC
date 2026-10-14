"""FFT 家族：np.fft.fft。"""
import numpy as np
from time import time


def main(event):
    n = int(event["n"])
    A = np.random.default_rng(0).random((n, n))
    t0 = time(); C = np.fft.fft(A, axis=1)
    return {"latency": time() - t0, "sum": float(abs(C[0, 0]))}
