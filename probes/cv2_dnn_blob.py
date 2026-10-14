"""自动生成探针（gen_probes.py）。"""
import numpy as np
import cv2
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    w=h=n
    img=(rng.random((h,w,3))*255).astype("uint8")
    t0=time()
    blob=cv2.dnn.blobFromImage(img, size=(300,300), swapRB=True, crop=False)
    return {"latency": time()-t0}
