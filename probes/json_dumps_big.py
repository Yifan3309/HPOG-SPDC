"""自动生成探针（gen_probes.py）。"""
import json
from time import time
def main(event):
    n=int(event["n"])
    obj={"a": list(range(n)), "b": {"c": n}}
    t0=time(); s=json.dumps(obj)
    return {"latency": time()-t0}
