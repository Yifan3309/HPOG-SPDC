"""自动生成探针（gen_probes.py）。"""
import igraph as ig
from time import time
def main(event):
    n=int(event["n"])
    g=ig.Graph.Barabasi(n, 3, directed=False)
    t0=time(); out=g.spanning_tree()
    return {"latency": time()-t0}
