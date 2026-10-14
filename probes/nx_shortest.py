"""自动生成探针（gen_probes.py）。"""
import networkx as nx
from time import time
def main(event):
    n=int(event["n"])
    G=nx.barabasi_albert_graph(n, 3, seed=0)
    t0=time(); out=nx.shortest_path_length(G, 0)
    return {"latency": time()-t0}
