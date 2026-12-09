"""Make a video look like the ESP32-CAM stream: grey-pad to 4:3, 320x240, JPEG q20, 15 fps.
Usage: prep_video.py in.mp4 out.mp4 [--chunk SECONDS]  (with --chunk, writes out_000.mp4, out_001.mp4, ...)"""
import argparse

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("src"); p.add_argument("dst")
p.add_argument("--chunk", type=float, default=0, help="split into clips of this many seconds (0 = one file)")
a = p.parse_args()

cap = cv2.VideoCapture(a.src)
step = max(1, round(cap.get(cv2.CAP_PROP_FPS) / 15))
per_chunk = int(a.chunk * 15) or None
out, n_out, k, i = None, 0, 0, 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i % step == 0:
        if out is None or (per_chunk and k == per_chunk):
            if out:
                out.release()
            name = a.dst.replace(".mp4", f"_{n_out:03d}.mp4") if per_chunk else a.dst
            out, n_out, k = cv2.VideoWriter(name, cv2.VideoWriter_fourcc(*"mp4v"), 15, (320, 240)), n_out + 1, 0
        h, w = f.shape[:2]
        W = max(w, round(h * 4 / 3)); H = round(W * 3 / 4)  # pad like data-build, no crop
        pad = np.full((H, W, 3), 114, np.uint8)
        pad[(H - h) // 2:(H - h) // 2 + h, (W - w) // 2:(W - w) // 2 + w] = f
        small = cv2.resize(pad, (320, 240), interpolation=cv2.INTER_AREA)
        out.write(cv2.imdecode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 20])[1], 1))
        k += 1
    i += 1
if out:
    out.release()
