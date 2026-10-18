"""Build fixed assets baked into the OpenWhisk runtime image.

Keeps action zips small and avoids downloading the 98MB ResNet model at every
cold start. Run at image build time; writes to /opt/ow_assets.
"""
import os

import cv2
import numpy as np

OUT = "/opt/ow_assets"
os.makedirs(OUT, exist_ok=True)


def make_face_video(path, frames=60, w=640, h=480):
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    out = cv2.VideoWriter(path, fourcc, 20.0, (w, h))
    if not out.isOpened():
        raise SystemExit("VideoWriter failed to open")
    for i in range(frames):
        img = np.full((h, w, 3), 30, np.uint8)
        x = 20 + i * 8
        cv2.rectangle(img, (x, 150), (x + 80, 230), (200, 200, 200), -1)
        cv2.circle(img, (320 + (i % 10) * 5, 320), 40, (120, 180, 220), -1)
        out.write(img)
    out.release()


if __name__ == "__main__":
    make_face_video(os.path.join(OUT, "face_sample.avi"))
    print("assets:", sorted(os.listdir(OUT)))
