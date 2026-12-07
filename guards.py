"""Shared live loop for run.py / run_gpu.py: newest-frame reader plus false-positive guards."""
import threading, time
from collections import defaultdict

import cv2


class LatestFrame:
    """Read the stream in its own thread and keep only the newest frame (no lag build-up on Wi-Fi)."""

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        assert self.cap.isOpened(), f"cannot open camera {src}"
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame, self.ok, self.seq = None, True, 0
        self.lock = threading.Lock()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            with self.lock:
                self.ok = ok
                if ok:
                    self.frame, self.seq = f, self.seq + 1
            if not ok:
                return  # shortcut: no reconnect; restart the script if the stream drops

    def read(self, last_seq):
        """Return (frame, seq) once a frame newer than last_seq exists; (None, seq) when the stream ended."""
        while True:
            with self.lock:
                if self.frame is not None and self.seq != last_seq:
                    return self.frame, self.seq
                if not self.ok:
                    return None, last_seq
            time.sleep(0.002)


def add_args(p):
    p.add_argument("--no-guards", action="store_true", help="plain detection, for before/after comparison")
    p.add_argument("--floor-y", type=float, default=0.35,
                   help="keep boxes whose bottom centre is below this fraction of frame height (0 = off). Tune from one sample frame")
    p.add_argument("--min-area", type=float, default=0.001, help="min box area, fraction of frame")
    p.add_argument("--max-area", type=float, default=0.5, help="max box area, fraction of frame")
    p.add_argument("--min-frames", type=int, default=3, help="show a track only after this many frames")
    p.add_argument("--person-model", default="yolo11n.pt", help="COCO model for the person filter")
    p.add_argument("--person-overlap", type=float, default=0.6, help="drop box if this share of it lies inside a person box")


def _inside(b, p):
    ix = max(0, min(b[2], p[2]) - max(b[0], p[0]))
    iy = max(0, min(b[3], p[3]) - max(b[1], p[1]))
    return ix * iy / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def run(model, a, title, **kw):
    """kw goes to model.predict/track (imgsz, conf, device, half)."""
    from ultralytics import YOLO
    guards = not a.no_guards
    person = YOLO(a.person_model) if guards else None
    seen = defaultdict(int)
    src = LatestFrame(a.cam)
    names, t, seq = model.names, time.perf_counter(), -1
    while True:
        frame, seq = src.read(seq)
        if frame is None:
            break
        h, w = frame.shape[:2]
        if guards:
            r = model.track(frame, persist=True, tracker="bytetrack.yaml", agnostic_nms=True, max_det=5, verbose=False, **kw)[0]
            pb = [x.tolist() for x in person.predict(frame, classes=[0], conf=0.4, imgsz=kw.get("imgsz", 416), verbose=False,
                                                     device=kw.get("device", "cpu"))[0].boxes.xyxy]
        else:
            r = model.predict(frame, verbose=False, **kw)[0]
            pb = []
        out = frame.copy()
        ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(r.boxes)
        for box, c, cl, i in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.int().tolist(), ids):
            if guards:
                area = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
                if i is not None:
                    seen[i] += 1
                if (box[3] < a.floor_y * h or not a.min_area <= area <= a.max_area
                        or any(_inside(box, p) > a.person_overlap for p in pb)
                        or i is None or seen[i] < a.min_frames):
                    continue
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, f"{names[cl]} {c:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        now = time.perf_counter()
        cv2.putText(out, f"{1 / (now - t):.1f} FPS{'' if guards else ' (no guards)'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        t = now
        cv2.imshow(title, out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()
