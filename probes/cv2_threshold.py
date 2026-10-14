"""自动生成探针（gen_probes.py）。"""
import numpy as np
import cv2
from time import time
def main(event):
    n=int(event["n"]); rng=np.random.default_rng(0)
    w=h=n
    img=(rng.random((h,w,3))*255).astype("uint8")
    k=41
    kernel=np.ones((k,k), np.float32)/(k*k)
    M=np.float32([[1,0,10],[0,1,10]])
    mx,my=np.meshgrid(np.arange(w,dtype=np.float32), np.arange(h,dtype=np.float32))
    from cv2 import (GaussianBlur, medianBlur, resize, cvtColor, threshold, Canny,
                     Sobel, filter2D, warpAffine, remap, COLOR_BGR2GRAY, THRESH_BINARY,
                     CV_32F, INTER_LINEAR)
    t0=time(); out=threshold(img, 127, 255, THRESH_BINARY)
    return {"latency": time()-t0}
