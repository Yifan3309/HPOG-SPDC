"""自动生成探针（gen_probes.py）。"""
import numpy as np
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    X=rng.random((n, 20)); y=(X[:,0] > 0.5).astype(int)
    from sklearn.cluster import KMeans; est=KMeans(n_clusters=8, n_init=3)
    t0=time(); out=est.fit(X)
    return {"latency": time()-t0}
