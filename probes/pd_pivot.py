"""自动生成探针（gen_probes.py）。"""
import numpy as np
import pandas as pd
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    m=max(1000, n//10)
    df=pd.DataFrame({"k": rng.integers(0, 100, m), "j": rng.integers(0, 20, m),
                     "v": rng.random(m)})
    df2=pd.DataFrame({"k": np.arange(100), "w": rng.random(100)})
    t0=time(); out=df.pivot_table(index='k', columns='j', values='v', aggfunc='mean')
    return {"latency": time()-t0}
