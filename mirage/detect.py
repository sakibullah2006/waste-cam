"""YOLO-World boxes with Mirage crop classification. Usage: uv run mirage/detect.py [video] [--every N] [--conf C]"""
import argparse
import collections
import time
from pathlib import Path

import cactus
import cv2
from ultralytics import YOLOWorld

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ("plastic", "paper", "other")
COLORS = {"plastic": (255, 128, 0), "paper": (0, 200, 255), "other": (180, 180, 180)}
FORM = {"material": {"enum": list(MATERIALS)}}


def classify_crop(vision, frame, xyxy):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    crop = frame[max(y1, 0):min(y2, h), max(x1, 0):min(x2, w)]
    result = vision.extract(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), FORM)
    choice = result["form"]["material"]
    probabilities = choice["probabilities"]
    material = max(MATERIALS, key=lambda name: probabilities[name])
    return material, probabilities[material], choice["value"] not in MATERIALS


p = argparse.ArgumentParser()
p.add_argument("video", nargs="?", default=str(ROOT / "test/input/video/01.mp4"))
p.add_argument("--out", default=str(ROOT / "mirage/out/01_mirage_crops.mp4"))
p.add_argument("--weights", default="yolov8s-worldv2.pt")
p.add_argument("--classes", nargs="+", default=["plastic bottle", "plastic bag", "snack wrapper", "paper", "cardboard"])
p.add_argument("--every", type=int, default=30, help="run both models on every Nth frame, reuse boxes between")
p.add_argument("--conf", type=float, default=0.1, help="YOLO-World candidate confidence")
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--max-crops", type=int, default=4, help="maximum Mirage calls per sampled frame")
a = p.parse_args()
if a.every < 1 or a.max_crops < 1:
    p.error("--every and --max-crops must be positive")

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {a.video}")
fps, W, H = cap.get(5), int(cap.get(3)), int(cap.get(4))
w = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
detector = YOLOWorld(a.weights)
detector.set_classes(a.classes)
vision = cactus.Mirage()
counts, names = collections.Counter(), collections.Counter()
boxes, i, n_det, n_mirage, abstentions = [], 0, 0, 0, 0
t_det, t_mirage = 0.0, 0.0

try:
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % a.every == 0:
            t = time.time()
            result = detector.predict(f, imgsz=a.imgsz, conf=a.conf, device="cpu", verbose=False)[0]
            t_det += time.time() - t
            n_det += 1
            detections = zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())
            detections = sorted(detections, key=lambda item: item[2], reverse=True)[:a.max_crops]
            boxes = []
            for xyxy, class_id, det_score in detections:
                name = detector.names[int(class_id)]
                t = time.time()
                material, material_score, abstained = classify_crop(vision, f, xyxy)
                t_mirage += time.time() - t
                n_mirage += 1
                abstentions += abstained
                boxes.append((material, material_score, abstained, name, det_score, xyxy))
                counts[material] += 1
                names[(material, name)] += 1
        for material, material_score, abstained, name, det_score, (x1, y1, x2, y2) in boxes:
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            flag = "?" if abstained else ""
            color = COLORS[material]
            cv2.rectangle(f, p1, p2, color, 2)
            label = f"{material}{flag} {material_score:.2f} | {name} {det_score:.2f}"
            cv2.putText(f, label, (p1[0], max(p1[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        w.write(f)
        i += 1
finally:
    cap.release()
    w.release()

print(f"{i} frames, YOLO-World ran on {n_det} ({t_det / max(n_det, 1) * 1000:.0f} ms/call)")
print(f"Mirage classified {n_mirage} crops ({t_mirage / max(n_mirage, 1):.2f} s/crop), {abstentions} abstentions, wrote {a.out}")
print("classifications per class:", dict(counts))
for (material, name), count in names.most_common():
    print(f"  {material:8s} {name}: {count}")
