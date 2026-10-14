"""threading 家族：队列分发（受 GIL）。"""
import queue
import threading
from time import time


def main(event):
    n = int(event["n"])
    q = queue.Queue()
    for _ in range(4):
        q.put(n // 4)
    out = [0]
    lock = threading.Lock()

    def worker():
        while True:
            try:
                k = q.get_nowait()
            except queue.Empty:
                return
            s = 0
            for j in range(k):
                s += j * j
            with lock:
                out[0] += s
            q.task_done()

    ts = [threading.Thread(target=worker) for _ in range(4)]
    t0 = time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return {"latency": time() - t0, "sum": out[0]}
