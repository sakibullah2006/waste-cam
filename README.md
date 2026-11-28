# waste-cam

Live webcam detection of `paper` and `plastic` waste with a YOLO11s model (trained on Kaggle, see `notebook/`).

## Layout
```
run.py            CPU webcam demo (OpenVINO, auto-exported on first run)
run_gpu.py        NVIDIA GPU webcam demo (CUDA, FP16)
weights/          best_v1.pt, best_v2.pt (+ cached best_<name>_<imgsz>_openvino_model/ folders)
notebook/         Kaggle training notebook
docs/             GPU_SETUP_WINDOWS.md
dataset/TACO/     upstream TACO dataset repo; not used by the scripts
```

## Run (CPU)
```bash
uv run run.py                       # --cam 0, --imgsz 416, --conf 0.4
uv run run.py --weights weights/best_v2.pt --imgsz 320   # faster, less accurate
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
The two are practically tied; `best_v2.pt` is marginally better on mAP50-95.
