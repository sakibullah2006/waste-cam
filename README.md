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

## Training and evaluation
Always on Kaggle, never locally (see `AGENTS.md`). Use `notebook/garbage-model-kaggle.ipynb`.
Local runs are limited to the webcam demos below.

## Run (CPU)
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
The two are practically tied on the test split; `best_v2.pt` is marginally better on mAP50-95, but it does worse on webcam video (see Known issue), so use `best_v1.pt`.
Both were trained at imgsz 960. Both files are tracked in git (about 19 MB each), so a clone can run them. Other files in `weights/` (OpenVINO exports) are gitignored and regenerated on first run.
