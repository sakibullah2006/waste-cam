"""Record webcam clips for the training set.
Keys: n = nothing held (negative), p = paper, l = plastic, b = both, space = stop clip, q = quit.
Clips go to data/raw/<session>/<tag>_<nnn>.mp4. A session = one room/lighting/person; split train/val by session."""
import argparse
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("--session", required=True, help="e.g. room1_alice")
p.add_argument("--cam", type=int, default=0)
a = p.parse_args()

TAGS = {ord("n"): "neg", ord("p"): "paper", ord("l"): "plastic", ord("b"): "both"}
out = Path("data/raw") / a.session
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(a.cam)
assert cap.isOpened(), f"cannot open camera {a.cam}"
fps = cap.get(cv2.CAP_PROP_FPS) or 30
w, tag = None, ""
while True:
    ok, f = cap.read()
    if not ok:
        break
    if w:
        w.write(f)
    view = f.copy()
    msg = f"REC {tag} (space=stop)" if w else "n=nothing p=paper l=plastic b=both q=quit"
    cv2.putText(view, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255) if w else (0, 255, 0), 2)
    cv2.imshow("record", view)
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        break
    if k == ord(" ") or k in TAGS:
        if w:
            w.release()
            w = None
        if k in TAGS:
            tag = TAGS[k]
            n = len(list(out.glob(f"{tag}_*.mp4"))) + 1
            w = cv2.VideoWriter(str(out / f"{tag}_{n:03d}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, f.shape[1::-1])
if w:
    w.release()
cap.release()
cv2.destroyAllWindows()
