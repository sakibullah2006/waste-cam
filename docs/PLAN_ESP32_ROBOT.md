# Plan: paper/plastic detector for an ESP32-CAM on a robot

Updated 2026-12-09.

## Status

| Step | Status |
|---|---|
| 1. Find ESP32 data | Done: [DATA_SOURCES.md](DATA_SOURCES.md). Roboflow licences still unverified, so none of those sets are used yet. |
| 2. Data notebook | Done: Kaggle kernel `data-build` ([notebook/data-build-push/](../notebook/data-build-push/)). |
| 3. Hard-negative mining | Done (round 1): kernel `hard-negative-mining` ([notebook/mine-push/](../notebook/mine-push/)). 224 hard negatives in `neg_pool`, 18 in val. |
| 4. Train at 320 | Running: kernel `train-320` ([notebook/train-push/](../notebook/train-push/)), pushed 2026-12-09. Runs `yolo11s` freeze 0 and 10, and `yolo11m` freeze 0. |
| 5. Score | Built into `train-320`; waiting for its output. |
| 6. Repeat | Not started. |
| 7. Server code | Mostly done in `guards.py`: newest-frame reader, floor area (`--floor-y`), person filter, ByteTrack with `--min-frames 3`, `agnostic_nms`, `max_det=5`, `--no-guards`. `run.py` exports OpenVINO on first run. Not yet tested on a real ESP32 stream. |
| 8. Deploy `--conf` | Waiting for step 5. |

Baseline to beat, `best_v1.pt` at imgsz 320 on `bg_only` (168 images, Kaggle output):

| conf | false boxes per image | images with a box |
|---|---|---|
| 0.25 | 0.387 | 31% |
| 0.4 | 0.143 | 14% |
| 0.5 | 0.101 | 10% |
| 0.6 | 0.054 | 5% |

## Problem
The model labels skin, clothes, people and other objects as `paper` or `plastic`. Causes (details in [RESEARCH_FALSE_POSITIVES.md](RESEARCH_FALSE_POSITIVES.md)):
- Trained at imgsz 960, run at 416. Measured on `test/input/video/01.mp4`: 33 person-sized false boxes at 416, 4 at 960.
- TACO shows litter on the ground outdoors. It has no close-up skin, clothes or indoor floors as negatives.
- The COCO backgrounds are random wide scenes, about 17% of the training set.

## Deployment facts
- Camera: ESP32-CAM, 320x240 stream, mounted at a fixed spot on a moving robot. The view is low and mostly floor.
- Inference runs on a server that reads the stream. The ESP32 cannot run YOLO11.
- Two servers: one with an NVIDIA GPU, one without. Keep both paths:
  - GPU: `run_gpu.py`, `yolo11m` allowed if FPS holds.
  - CPU: `run.py` with OpenVINO, `yolo11s` or smaller.
- The owner prepares no data and labels nothing by hand. All data is collected and labelled automatically.
- Owner approved pushing Kaggle notebooks (`kaggle kernels push`) and a private dataset on their Kaggle account. This uses their GPU quota.

## Expected failure modes on the robot
Legs, feet, shoes, socks, trousers, floor tiles, carpet, reflections, paper-coloured walls. Items beyond about 2 m will probably be missed at 320x240 whatever the model.

## Data sources (no manual work)

| Need | Source | Labels |
|---|---|---|
| Paper and plastic | TACO (already used), TrashNet, Open Images V7 (`Bottle`, `Plastic bag`, `Paper towel`, `Toilet paper`, `Tin can`), CC BY 4.0 Mendeley sets in the research notes | Existing boxes. TrashNet has none: draw them with Grounding DINO or OWLv2 on Kaggle GPU (single object per image, so reliable). |
| ESP32-CAM style images found online | Search Roboflow Universe, Kaggle, Hugging Face and Mendeley for datasets captured with ESP32-CAM or OV2640 (litter, bins, floor, indoor robot views) | Use existing labels if they are paper/plastic. Otherwise auto-label with the open-vocabulary detector, or use as empty-label negatives after filtering. No named dataset is confirmed yet; Step 1 finds them. |
| Look-alikes that are not waste | Open Images V7: `Human leg`, `Human foot`, `Footwear`, `Human hand`, `Human arm`, `Human face`, `Jeans`, `Trousers`, `Clothing`, `Carpet`, `Curtain`. Indoor floor scenes (ADE20K or similar, availability to be checked). | Empty labels. Drop any image that also holds a paper or plastic class. |
| Floor litter seen from low down | Synthetic: paste TACO object cut-outs onto the floor images | Exact boxes from the paste position. |
| ESP32 look | Applied to every image above: resize to 320x240, JPEG quality 10-30, noise, colour shift, blur | None needed. |

Rules for every source: check the licence before it goes into the published dataset. Leave out anything without a clear licence that allows this use.

## Steps
1. **Find ESP32-CAM data online.** Search the sites above, record name, URL, size, licence and labels in `docs/DATA_SOURCES.md`. Keep only usable ones.
2. **Data notebook** `notebook/data-build.ipynb`. Downloads sources, filters, auto-labels, builds composites, applies the ESP32 degradation, splits train/val/test, and builds `bg_only` (negatives for scoring). Publishes a private Kaggle dataset. Splits are by source or by image group, not by random frame.
3. **Hard-negative mining.** Run `best_v1.pt` over the negative pool. Images where it draws a box become training negatives with empty labels. Keep all backgrounds at about 10-15% of the training set. Delete `*.cache` after editing labels.
4. **Train** at `imgsz=320`, `multi_scale=0.25`, COCO-pretrained weights, motion-blur and JPEG augmentation. `yolo11s` always. `yolo11m` for the GPU server. Compare `freeze=10` against `freeze=0`.
5. **Score**, on Kaggle only:
   - False boxes per image and share of images with at least one box, on `bg_only`, at conf 0.25, 0.4, 0.5, 0.6.
   - mAP and precision/recall on the ESP32-degraded test split.
   - A/B against `best_v1.pt` at 320 and 960.
   - Take numbers only from Kaggle output.
6. **Repeat** mining and retraining until false boxes per image stops falling.
7. **Server code** (code only, no data, can start first):
   - Read the stream in its own thread, keep only the newest frame. URL: `--cam http://<esp-ip>:81/stream` (not yet tested on a real board).
   - Ground mask: keep boxes whose bottom centre lies in the floor area. Needs camera height and angle, or one sample frame.
   - Person filter with COCO `yolo11n.pt` (`classes=[0]`), drop boxes mostly inside a person box. Low legs may be missed, so check on footage.
   - ByteTrack (`model.track(persist=True)`), show an item only after 3 or more frames.
   - Box-size limits, `agnostic_nms=True`, `max_det=5`.
   - `--no-guards` flag for before/after comparison.
   - Export: OpenVINO at 320 for the CPU server, `.pt` FP16 for the GPU server.
8. **Pick deploy `--conf`** from the precision/recall curve, not from val at 0.001.

## Optional, off by default: robot capture
`capture.py` saves one frame every few seconds from the live stream while the robot drives. No labelling by the owner: frames where a large detector sees no paper or plastic become negatives, the rest get rough auto-labels. Real ESP32 frames would raise accuracy more than anything else. Not started; owner has not answered this yet.

## Risks
- Scores are measured on simulated or found ESP32 images until the model runs on the real robot. The match is unknown.
- Auto-labels contain mistakes. They are good enough to train on, but scores will be a little off.
- Online ESP32 datasets may be few, small or unlicensed. If Step 1 finds too little, the degradation pipeline carries the ESP32 look.
- Stream lag on Wi-Fi.
- Unchecked so far: Open Images class names, download sizes, whether ADE20K can be fetched in a Kaggle notebook, whether the stream URL works in `run.py`.

## Kaggle
Notebooks go in `notebook/` and run with `kaggle kernels push`. No training, validation or dataset-heavy work on this machine (see `AGENTS.md`).
