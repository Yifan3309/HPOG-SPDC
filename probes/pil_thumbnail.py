"""自动生成探针（gen_probes.py）。"""
import numpy as np
from PIL import Image, ImageFilter
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    w=h=n
    arr=(rng.random((h,w,3))*255).astype("uint8")
    im=Image.fromarray(arr)
    t0=time(); out=(lambda x: (x.thumbnail((w//2, h//2)), x)[1])(im.copy())
    return {"latency": time()-t0}
