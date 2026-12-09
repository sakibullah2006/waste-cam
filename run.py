"""Webcam detection, CPU only (GPU: run_gpu.py). First run exports the weights to OpenVINO (faster on CPU)."""
import argparse
from pathlib import Path

from ultralytics import YOLO

import guards

p = argparse.ArgumentParser()
p.add_argument("--weights", default="weights/best_s_f0.pt")
p.add_argument("--cam", type=lambda s: int(s) if s.isdigit() else s, default=0, help="camera index, video file, or ESP32 stream http://<esp-ip>:81/stream")
p.add_argument("--imgsz", type=int, default=320, help="match the training size; the ESP32 sends 320x240")
p.add_argument("--conf", type=float, default=0.4)
guards.add_args(p)
a = p.parse_args()

pt = Path(a.weights)
ov = pt.with_name(f"{pt.stem}_{a.imgsz}_openvino_model")  # input size is baked in at export, so cache per size
if not ov.exists():
    Path(YOLO(str(pt)).export(format="openvino", imgsz=a.imgsz)).rename(ov)
model = YOLO(str(ov), task="detect")

guards.run(model, a, "waste-cam (q to quit)", imgsz=a.imgsz, conf=a.conf, device="cpu")
