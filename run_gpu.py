"""Webcam detection on an NVIDIA GPU (CUDA, FP16). See GPU_SETUP_WINDOWS.md."""
import argparse

import torch
from ultralytics import YOLO

import guards

p = argparse.ArgumentParser()
p.add_argument("--weights", default="weights/best_v1.pt")
p.add_argument("--cam", type=lambda s: int(s) if s.isdigit() else s, default=0, help="camera index, video file, or ESP32 stream http://<esp-ip>:81/stream")
p.add_argument("--imgsz", type=int, default=960, help="960 = training size; lower = faster")
p.add_argument("--conf", type=float, default=0.4)
guards.add_args(p)
a = p.parse_args()

assert torch.cuda.is_available(), "CUDA not available: install the CUDA build of torch (see GPU_SETUP_WINDOWS.md)"
model = YOLO(a.weights)

guards.run(model, a, "waste-cam GPU (q to quit)", imgsz=a.imgsz, conf=a.conf, device=0, half=True)
