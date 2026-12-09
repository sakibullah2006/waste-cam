# Plan: paper/plastic detector for an ESP32-CAM on a robot

Updated 2026-12-09.

## Status

| Step | Status |
|---|---|
| 1. Find ESP32 data | Done: [DATA_SOURCES.md](DATA_SOURCES.md). Roboflow licences still unverified, so none of those sets are used yet. |
| 2. Data notebook | Done: Kaggle kernel `data-build` ([notebook/data-build-push/](../notebook/data-build-push/)). |
| 3. Hard-negative mining | Done (round 1): kernel `hard-negative-mining` ([notebook/mine-push/](../notebook/mine-push/)). 224 hard negatives in `neg_pool`, 18 in val. |
| 4. Train at 320 | Done (round 1): kernel `train-320` ([notebook/train-push/](../notebook/train-push/)). Trained `yolo11s` freeze 0 and 10, `yolo11m` freeze 0 on 4156 positives plus 15% backgrounds (224 hard, 509 easy). Weights in private dataset `train-320-weights`. |
| 5. Score | Done (round 1), results below. `s_f0` (`yolo11s`, freeze 0) is the pick for both servers. |
| 6. Repeat | Done (round 2), results below. Mined with the union of `best_v1.pt` and `best_s_f0.pt` (341 hard negatives in `neg_pool`, 25 in val) and retrained `s_f0` as `s_f0_r2`. No clear gain, so `s_f0` round 1 stays the pick. Round 2 weights are not in a Kaggle dataset yet. Next: stop mining, or enlarge the pool by re-running `data-build` with bigger `N_OI_PER_CLASS` / `N_FLOOR` (`neg_pool` has 744 empty images, 341 already used). |
| 7. Server code | Mostly done in `guards.py`: newest-frame reader, floor area (`--floor-y`), person filter, ByteTrack with `--min-frames 3`, `agnostic_nms`, `max_det=5`, `--no-guards`. `run.py` exports OpenVINO on first run. Not yet tested on a real ESP32 stream. Tested on a simulated stream (`prep_video.py` copy of `test/input/video/01.mp4`, 416 frames): 65 raw boxes at conf 0.4, 27 kept. The person filter (`--person-overlap 0.6`) drops correct boxes on held bottles and paper (21 only by it); raising it to 0.9 keeps 39 but still drops some, so the default is unchanged until there is a robot-view video. The 3-frame tracking rule hides each new object for two frames. |
| 8. Deploy `--conf` | Done in code: `run.py` and `run_gpu.py` default to `weights/best_s_f0.pt` (round 1), `--imgsz 320`, `--conf 0.4` (precision 0.64, recall 0.23, 0.11 false boxes per image before the guards). Still to confirm on real ESP32 frames; lower to 0.25 if recall is too low (0.22 false boxes per image). |

## Round 1 results (Kaggle, `train-320` version 2, 2026-12-09)

`bg_only` false boxes per image (168 images, all should be empty):

| model | imgsz | @0.25 | @0.4 | @0.5 | @0.6 |
|---|---|---|---|---|---|
| `best_v1.pt` | 960 | 1.357 | 0.667 | 0.429 | 0.286 |
| `best_v1.pt` | 320 | 0.387 | 0.143 | 0.101 | 0.054 |
| `s_f0` | 320 | 0.220 | 0.107 | 0.071 | 0.048 |
| `s_f10` | 320 | 0.125 | 0.071 | 0.054 | 0.042 |
| `m_f0` | 320 | 0.238 | 0.113 | 0.071 | 0.042 |

Test split (263 images, 474 objects, ESP32-degraded), precision/recall per conf:

| model | imgsz | mAP50 | mAP50-95 | @0.25 | @0.4 | @0.5 | @0.6 |
|---|---|---|---|---|---|---|---|
| `best_v1.pt` | 960 | 0.016 | 0.009 | 0.10/0.07 | 0.09/0.03 | 0.09/0.02 | 0.07/0.01 |
| `best_v1.pt` | 320 | 0.039 | 0.026 | 0.19/0.05 | 0.31/0.04 | 0.34/0.03 | 0.30/0.01 |
| `s_f0` | 320 | 0.315 | 0.211 | 0.54/0.31 | 0.64/0.23 | 0.72/0.20 | 0.79/0.15 |
| `s_f10` | 320 | 0.265 | 0.166 | 0.50/0.28 | 0.62/0.22 | 0.65/0.17 | 0.72/0.13 |
| `m_f0` | 320 | 0.329 | 0.217 | 0.57/0.29 | 0.67/0.22 | 0.73/0.19 | 0.81/0.15 |

Findings:
- `best_v1.pt` barely works on ESP32-style images, and is worse at 960 than at 320.
- `s_f0` cuts false boxes by about 43% at conf 0.25 and finds about 6 times as many items as `best_v1.pt`. At conf 0.5 and above the false-box gap is within 1-2 boxes over 168 images, which is noise.
- `m_f0` is no better than `s_f0` for twice the size, so the GPU server uses `s_f0` too.
- `s_f10` makes the fewest false boxes but finds fewer items; at equal recall it is about even with `s_f0`.
- Recall is low (0.31 at conf 0.25). Part of it is objects too small at 320x240.
- This test split is not the old 123-image one, so these mAP values do not compare with the README.

## Round 2 results (Kaggle, `train-320` version 3, 2026-12-09)

`bg_only` false boxes per image (168 images, all should be empty):

| model | imgsz | @0.25 | @0.4 | @0.5 | @0.6 |
|---|---|---|---|---|---|
| `best_v1.pt` | 320 | 0.387 | 0.143 | 0.101 | 0.054 |
| `s_f0` round 1 | 320 | 0.220 | 0.107 | 0.071 | 0.048 |
| `s_f0_r2` | 320 | 0.268 | 0.089 | 0.060 | 0.030 |

Test split (263 images): `s_f0` round 1 mAP50 0.315, mAP50-95 0.211, P/R@0.4 0.64/0.23. `s_f0_r2` mAP50 0.290, mAP50-95 0.183, P/R@0.4 0.59/0.22.

Findings:
- `s_f0_r2` has fewer false boxes at conf 0.4 and above, but more at 0.25, and lower mAP and precision.
- The differences are within noise on 168 `bg_only` images. Val now holds 25 hard negatives instead of 18, so the two rounds are not strictly comparable.
- No clear gain from round 2. Do not call `s_f0_r2` better; `s_f0` round 1 is the safer pick unless more evidence shows otherwise.
- All scores are on simulated, degraded images, not the real robot camera.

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
`capture.py --session <name> --cam http://<ip>:81/stream` saves one frame every 3 s (skips near-duplicates) to `data/robot/<session>/` (git-ignored). Tested on a fake stream only. Auto-labelling: Kaggle kernel `auto-label-robot` ([notebook/autolabel-push/](../notebook/autolabel-push/)), written, not run. It needs the frames uploaded as private dataset `robot-frames` (contents of `data/robot/`). YOLO-World x plus `s_f0`: negatives where YOLO-World sees nothing, labels where both agree, the rest skipped; check `preview.jpg`. Training: kernel `train-robot` ([notebook/train-robot-push/](../notebook/train-robot-push/)), written, not run. Retrains `s_f0` with the labelled and empty robot frames; sessions listed in `HOLDOUT` are never trained on and only score false boxes per image on empty robot frames. Recall on robot frames is not reported because the labels favour `s_f0`. Needs real frames first.

## Risks
- Scores are measured on simulated or found ESP32 images until the model runs on the real robot. The match is unknown.
- Auto-labels contain mistakes. They are good enough to train on, but scores will be a little off.
- Online ESP32 datasets may be few, small or unlicensed. If Step 1 finds too little, the degradation pipeline carries the ESP32 look.
- Stream lag on Wi-Fi.
- Unchecked so far: Open Images class names, download sizes, whether ADE20K can be fetched in a Kaggle notebook, whether the stream URL works in `run.py`.

## Kaggle
Notebooks go in `notebook/` and run with `kaggle kernels push`. No training, validation or dataset-heavy work on this machine (see `AGENTS.md`).
