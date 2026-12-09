"""Make a video look like the ESP32-CAM stream: grey-pad to 4:3, 320x240, JPEG q20, 15 fps. Usage: prep_video.py in.mp4 out.mp4"""
import sys

import cv2
import numpy as np

cap = cv2.VideoCapture(sys.argv[1])
step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 15))
out = cv2.VideoWriter(sys.argv[2], cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240))
i = 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % step == 0:
        h, w = f.shape[:2]
        W = max(w, round(h * 4 / 3)); H = round(W * 3 / 4)  # pad like data-build, no crop
        pad = np.full((H, W, 3), 114, np.uint8)
        pad[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w] = f
        small = cv2.resize(pad, (320, 240), interpolation=cv2.INTER_AREA)
        out.write(cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], 1))
    i += 1
out.release()
