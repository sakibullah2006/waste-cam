"""Webcam detection on an NVIDIA GPU (CUDA, FP16). See GPU_SETUP_WINDOWS.md."""
import argparse, time

import cv2
import torch
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", default="weights/best_v1.pt")
p.add_argument("--cam", type=lambda s: int(s) if s.isdigit() else s, default=0, help="camera index or video file path")
p.add_argument("--imgsz", type=int, default=960, help="960 = training size; lower = faster")
p.add_argument("--conf", type=float, default=0.4)
a = p.parse_args()

assert torch.cuda.is_available(), "CUDA not available: install the CUDA build of torch (see GPU_SETUP_WINDOWS.md)"
model = YOLO(a.weights)

cap = cv2.VideoCapture(a.cam)
assert cap.isOpened(), f"cannot open camera {a.cam}"
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # drop stale frames to keep latency low
t = time.perf_counter()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    out = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=0, half=True, verbose=False)[0].plot()
    now = time.perf_counter()
    cv2.putText(out, f"{1 / (now - t):.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    t = now
    cv2.imshow("waste-cam GPU (q to quit)", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
