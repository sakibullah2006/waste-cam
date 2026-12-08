"""Sample frames from data/raw/<session>/*.mp4 into data/frames/<session>/{images,labels}.
Frames from neg_* clips get an empty label file (= background). All other frames still need boxes
drawn (CVAT / Roboflow / Label Studio, YOLO format, 0=paper 1=plastic) with every item labelled."""
import argparse
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("--raw", default="data/raw")
p.add_argument("--out", default="data/frames")
p.add_argument("--step", type=int, default=15, help="look at every Nth frame")
p.add_argument("--min-diff", type=float, default=4.0, help="skip a frame closer than this (0-255 mean) to the last kept one")
a = p.parse_args()

for clip in sorted(Path(a.raw).glob("*/*.mp4")):
    img, lbl = (Path(a.out) / clip.parent.name / d for d in ("images", "labels"))
    img.mkdir(parents=True, exist_ok=True)
    lbl.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(clip))
    i = kept = 0
    last = None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % a.step == 0:
            g = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (32, 18)).astype("float32")
            if last is None or abs(g - last).mean() >= a.min_diff:
                name = f"{clip.stem}_{i:05d}"
                cv2.imwrite(str(img / f"{name}.jpg"), f)
                if clip.stem.startswith("neg"):
                    (lbl / f"{name}.txt").write_text("")
                last, kept = g, kept + 1
        i += 1
    print(f"{clip}: kept {kept} frames")
