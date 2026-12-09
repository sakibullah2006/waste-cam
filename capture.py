"""Save one frame every --every seconds from the ESP32 stream while the robot drives. Frames go to data/robot/<session>/ as they came off the camera (no labels; auto-labelling runs later on Kaggle). Ctrl+C to stop."""
import argparse
import time
from pathlib import Path

import cv2

from guards import LatestFrame

p = argparse.ArgumentParser()
p.add_argument("--session", required=True, help="e.g. hall_day, kitchen_lamp; keep rooms/lighting apart so val can be a whole session")
p.add_argument("--cam", type=lambda s: int(s) if s.isdigit() else s, default=0, help="http://<esp-ip>:81/stream")
p.add_argument("--every", type=float, default=3.0, help="seconds between saved frames")
p.add_argument("--min-diff", type=float, default=4.0, help="skip a frame this close (0-255 mean) to the last saved one, e.g. robot standing still")
a = p.parse_args()

out = Path("data/robot") / a.session
out.mkdir(parents=True, exist_ok=True)
src, seq, last, n = LatestFrame(a.cam), -1, None, len(list(out.glob("*.jpg")))
try:
    while True:
        frame, seq = src.read(seq)
        if frame is None:
            print("stream ended; restart to reconnect")  # shortcut: LatestFrame does not reconnect
            break
        g = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18)).astype("float32")
        if last is None or abs(g - last).mean() >= a.min_diff:
            cv2.imwrite(str(out / f"{a.session}_{n:05d}.jpg"), frame)
            last, n = g, n + 1
            print(f"\r{n} frames in {out}", end="", flush=True)
        time.sleep(a.every)
        seq = -1  # drop frames that arrived while sleeping
except KeyboardInterrupt:
    pass
print(f"\nsaved {n} frames to {out}")
