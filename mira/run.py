"""Run the MIRA-AI detector (https://huggingface.co/Jeremy341/MIRA-AI) on a video, resized to 320 px first.

Usage: uv run mira/run.py [video] [--width 320] [--imgsz 320] [--conf 0.10] [--classes paper plastic]
"""
import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
REPO = "Jeremy341/MIRA-AI"
COLORS = {"paper": (0, 200, 255), "plastic": (255, 128, 0), "glass": (0, 255, 0),
          "metal": (255, 255, 0), "trash": (180, 180, 180)}

p = argparse.ArgumentParser()
p.add_argument("video", nargs="?", default=str(ROOT / "test/input/video/01.mp4"))
p.add_argument("--out", default=str(ROOT / "mira/out/01_mira_320.mp4"))
p.add_argument("--model", default="mira_exp019.pt", help="file in mira/weights/, downloaded from HF if missing")
p.add_argument("--width", type=int, default=320, help="resize each frame to this width before inference")
p.add_argument("--imgsz", type=int, default=320, help="MIRA inference size")
p.add_argument("--conf", type=float, default=0.10, help="MIRA ships 0.25; this video needs lower")
p.add_argument("--max-area", type=float, default=0.15, help="drop boxes larger than this share of the frame; without it MIRA draws frame-filling boxes on the curtain")
p.add_argument("--classes", nargs="+", default=["paper", "plastic"], help="classes to draw (glass metal trash)")
a = p.parse_args()
if a.width < 1 or a.imgsz < 1:
    p.error("--width and --imgsz must be positive")

weights = Path(a.model)
if not weights.exists():
    weights = Path(hf_hub_download(REPO, a.model, local_dir=ROOT / "mira/weights"))
model = YOLO(str(weights))
wanted = {c for c in a.classes if c in model.names.values()}
unknown = set(a.classes) - set(model.names.values())
if unknown:
    p.error(f"unknown classes {sorted(unknown)}; choose from {sorted(model.names.values())}")

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {a.video}")
fps, W, H = cap.get(5), int(cap.get(3)), int(cap.get(4))
src_w, src_h = a.width, round(H * a.width / W)
w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (src_w, src_h))
counts, i, t = Counter(), 0, 0.0

try:
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (src_w, src_h))
        s = time.time()
        result = model.predict(f, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
        t += time.time() - s
        for xyxy, class_id, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.int().tolist(),
                                         result.boxes.conf.tolist()):
            name = model.names[class_id]
            area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]) / (src_w * src_h)
            if name not in wanted or area > a.max_area:
                continue
            counts[name] += 1
            p1, p2 = (int(xyxy[0]), int(xyxy[1])), (int(xyxy[2]), int(xyxy[3]))
            color = COLORS[name]
            cv2.rectangle(f, p1, p2, color, 2)
            label = f"{name} {score:.2f}"
            size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            tx = min(max(p1[0], 0), src_w - size[0] - 2)
            ty = p1[1] - 6 if p1[1] > 14 else p1[1] + 16
            cv2.putText(f, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        w.write(f)
        i += 1
finally:
    cap.release()
    w.release()

print(f"{i} frames at {src_w}x{src_h}, MIRA {a.model} ran {t / max(i, 1) * 1000:.0f} ms/frame "
      f"({1 / max(t / max(i, 1), 1e-9):.1f} FPS), conf>={a.conf}, wrote {a.out}")
print("detections per class:", dict(counts) or "none")
