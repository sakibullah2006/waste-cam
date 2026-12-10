# waste-cam

Live webcam detection of `paper` and `plastic` waste with a YOLO11s model (trained on Kaggle, see `notebook/`).

## Layout
```
run.py            CPU webcam demo (OpenVINO, auto-exported on first run)
run_gpu.py        NVIDIA GPU webcam demo (CUDA, FP16)
weights/          best_v1.pt, best_v2.pt (+ cached best_<name>_<imgsz>_openvino_model/ folders)
notebook/         Kaggle training notebook
docs/             GPU_SETUP_WINDOWS.md, RESEARCH_FALSE_POSITIVES.md
dataset/TACO/     upstream TACO dataset repo; not used by the scripts
AGENTS.md         rules for coding agents (CLAUDE.md imports it)
```

## Quickstart (test the model after cloning)
Needs [uv](https://docs.astral.sh/uv/) and Python 3.10-3.12.
```bash
git clone <repo-url> && cd waste-cam
uv sync
uv run run.py --cam test/input/video/01.mp4   # sample video, no webcam needed; q quits
uv run run.py                                 # live webcam instead
```
The first run exports the weights to OpenVINO (about a minute), then reuses the export.
`--cam` takes a camera index or a path to any video file.

## Known issue: false positives
The model labels people, plain backgrounds (curtain, shirt) and random objects as `paper` or `plastic`.
Measured on `test/input/video/01.mp4` (conf 0.4, `best_v1.pt`): 33 person/curtain-sized boxes at imgsz 416 (the CPU default) vs 4 at 960 (the training size).
`best_v2.pt` finds almost nothing in webcam video, not even a bottle.
Likely causes: inference size differs from training size, no webcam-style negatives in training, and TACO (ground litter) differs from items held in hand.
Ranked fixes and sources: [docs/RESEARCH_FALSE_POSITIVES.md](docs/RESEARCH_FALSE_POSITIVES.md).
Short version: retrain at 416 with your own webcam frames (including empty-label negatives), then add runtime guards (person mask, box-area filter, higher `--conf`).

## Tried and rejected
Both were run on `test/input/video/01.mp4` (a person in front of a magenta curtain, holding a snack wrapper and a white paper sheet). Neither is good enough to replace the trained YOLO11s model; kept as reference code only.

| Attempt | What it was | Result |
|---|---|---|
| `mirage/detect.py` | YOLO-World boxes + Mirage VLM crop classification | **Failed.** At the default `--conf 0.1` YOLO-World returns no boxes at all on this video (0 crops classified). At `--conf 0.01`, sampling 9 frames gives 11 crops: `paper` 9 / `plastic` 2, with 3 abstentions, and only 2 of the 11 come from the `paper` prompt. Mirage costs 3.4 s/crop, so it cannot run live on the CPU budget. |
| `mira/run.py` | [MIRA-AI](https://huggingface.co/Jeremy341/MIRA-AI) `mira_exp019.pt` (YOLO11n, glass/metal/paper/plastic/trash), frames pre-resized to 320 px | **Failed.** 831 frames, 320x180, 13-23 FPS on CPU (it varies with machine load). `paper` 3 boxes, `plastic` 13. The only plastic hit lands on the person's head or the bottle, not the wrapper; the paper sheet is caught as `trash` at 0.37. Without `--max-area 0.15` it draws frame-filling `paper` boxes on the curtain; at 640 it is worse (483 `glass` boxes). Trained on tabletop/wild litter, not items held in hand, so it has the same domain gap as `best_v1.pt`. |

## Collect your own training data
The model needs frames from your own camera (see Known issue). Do this on the machine with the webcam:
```bash
uv run record.py --session room1_alice   # n=nothing held, p=paper, l=plastic, b=both, space=stop, q=quit
uv run sample_frames.py                  # data/raw/<session>/*.mp4 -> data/frames/<session>/{images,labels}
```
- Record several clips per tag: `n` clips with nothing held (waving, different shirts, a white sheet or notebook that is not waste), and `p` / `l` clips with items at different distances, including motion blur.
- One session = one room/lighting/person. Keep whole sessions out of training for the held-out test set.
- `neg_*` frames get empty label files automatically. Label the other frames with boxes (YOLO format, 0=paper, 1=plastic) in CVAT, Roboflow or Label Studio, and label every item.
- `data/` is gitignored. Upload `data/frames` to Kaggle as a dataset to train.

## Training and evaluation
Always on Kaggle, never locally (see `AGENTS.md`). Use `notebook/garbage-model-kaggle.ipynb`.
Local runs are limited to the webcam demos below.

## Run (CPU)
Current model is `weights/best_s_f0.pt` at imgsz 320; see [docs/USING_S_F0.md](docs/USING_S_F0.md). The defaults below are for the older `best_v1.pt`.
```bash
uv run run.py                       # --cam 0, --imgsz 416, --conf 0.4
uv run run.py --conf 0.6            # fewer false boxes
uv run run.py --imgsz 960           # training size, fewer false boxes, slow on CPU
```
Press `q` to quit. List cameras with `ls /dev/video*`; on this laptop `0` is the webcam, `2` is DroidCam.

## Run (GPU)
See [docs/GPU_SETUP_WINDOWS.md](docs/GPU_SETUP_WINDOWS.md).

## Weights
Test-split scores (`taco_pp_plus`, 123 images, imgsz 960):

| File | Kaggle dataset `garbage-weights-1` | mAP50 | mAP50-95 |
|---|---|---|---|
| `best_v1.pt` | version 1 (identical metrics) | 0.382 | 0.286 |
| `best_v2.pt` | version 3 (identical file) | 0.382 | 0.292 |

The file names follow the training runs, not the Kaggle version numbers (Kaggle version 2 no longer exists).
The two are practically tied on the test split; `best_v2.pt` is marginally better on mAP50-95, but on webcam video neither is reliable (see Known issue): `best_v1.pt` gives many wrong boxes, `best_v2.pt` almost no detections. `run.py` defaults to `best_v1.pt` for historical reasons, not because it was shown to be better.
Both were trained at imgsz 960. Both files are tracked in git (about 19 MB each), so a clone can run them. Other files in `weights/` (OpenVINO exports) are gitignored and regenerated on first run.
