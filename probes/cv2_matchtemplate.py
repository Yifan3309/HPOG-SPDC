"""自动生成探针（gen_probes.py）。"""
import numpy as np
import cv2
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    w=h=n
    img=(rng.random((h,w))*255).astype("uint8")
    tpl=img[10:80, 10:80].copy()
    t0=time(); out=cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF)
    return {"latency": time()-t0}
