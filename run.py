"""Webcam detection, CPU only (GPU: run_gpu.py). First run exports the weights to OpenVINO (faster on CPU)."""
import argparse, time
from pathlib import Path

import cv2
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("--weights", default="weights/best_v1.pt")
p.add_argument("--cam", type=lambda s: int(s) if s.isdigit() else s, default=0, help="camera index or video file path")
p.add_argument("--imgsz", type=int, default=416, help="lower (e.g. 320) = faster, less accurate")
p.add_argument("--conf", type=float, default=0.4)
a = p.parse_args()

pt = Path(a.weights)
ov = pt.with_name(f"{pt.stem}_{a.imgsz}_openvino_model")  # input size is baked in at export, so cache per size
if not ov.exists():
    Path(YOLO(str(pt)).export(format="openvino", imgsz=a.imgsz)).rename(ov)
model = YOLO(str(ov), task="detect")

cap = cv2.VideoCapture(a.cam)
assert cap.isOpened(), f"cannot open camera {a.cam}"
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # drop stale frames to keep latency low
t = time.perf_counter()
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    out = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0].plot()
    now = time.perf_counter()
    cv2.putText(out, f"{1 / (now - t):.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    t = now
    cv2.imshow("waste-cam (q to quit)", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
