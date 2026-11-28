# False positives on webcam (people, curtains, shirts): research notes

Web research only, nothing run locally. "unverified" = not confirmed at a primary source.
Ultralytics docs fetched 2026-11-29; docs change often, re-check args before relying on them.

## Summary (cheapest / highest impact first)
1. Run inference at the size you trained at. Retrain at imgsz 416 (or 480) and export OpenVINO at the same size. Maintainers: results degrade when predict size differs from train size.
2. Add in-domain webcam frames: ~100s of empty-label hard negatives (people, curtains, shirts, walls, white sheets) plus labelled in-hand paper/plastic frames. TACO is ground litter; the gap is the likely root cause.
3. Cheap runtime guards, no retrain: a COCO `person` box mask, `agnostic_nms=True`, per-class `conf` of 0.5+, min/max box-area filter, N-of-M frame vote or tracker ID persistence.
4. Retrain with `freeze=10`, motion-blur augmentation, close_mosaic, val on a webcam holdout, report FP/img on a background-only set.
5. Use YOLO-World/YOLOE/OWLv2 offline to auto-label webcam frames, not as a live second stage on the i7-7500U.

## 1. Background / negative images in Ultralytics
Finding:
- Dataset docs: "If there are no objects in an image, no `*.txt` file is required." https://docs.ultralytics.com/datasets/detect/
- Fine-tuning guide: "Individual missing or empty label files are treated as background images". https://docs.ultralytics.com/guides/finetuning-guide/
- Tips guide (YOLOv5 page, still the official wording): "about 0-10% background images to help reduce FPs", no labels needed. https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/
- Maintainer (Jan 2025): add non-target images without labels "~5-10% of total"; "too many backgrounds can degrade performance". https://github.com/ultralytics/ultralytics/issues/18809
- Maintainer: backgrounds should resemble the deployment environment; an empty `.txt` per image is the safe form; `0 0 0 0` boxes are invalid. https://github.com/ultralytics/ultralytics/issues/12941
- Hard negatives: false positives need the offending images added as background and a retrain; one reply suggests ~100-200 such null images (a community reply, not official guidance). Delete `labels/*.cache` after editing labels. https://github.com/orgs/ultralytics/discussions/23043
- Same thread (maintainer): a detector-then-classifier second stage only helps if the classifier is trained on your own domain with the same hard negatives.

Recommendation:
- The v4 set has 500 COCO val2017 backgrounds on ~2966 train imgs (~17%), above the 10% cap, and they are random COCO scenes, not webcam scenes. Replace/augment with webcam hard negatives (you in front of the curtain, plain shirts, white sheets, hands, bottles of other materials if they are not targets).
- Keep total background share around 10-15% and watch val; cut if mAP drops (maintainer cap is ~10%).
- Write explicit empty `.txt` files; delete `*.cache` in the Kaggle input copy.
- Check COCO val2017 licensing before redistributing: unverified (cocodataset.org terms page did not render for the fetch).

## 2. Train vs inference imgsz
Finding:
- Maintainer: at predict time the image is resized to `imgsz`; if it differs from training "the inference might be less accurate because the network was optimized for the training size". https://github.com/ultralytics/ultralytics/issues/3971
- Official tips: "Best inference results are obtained at the same --img as the training was run at". https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/
- Export: if `imgsz` is not passed, export reuses the training size in the checkpoint; static exports pad to the full `imgsz`; `dynamic=True` allows other sizes. https://docs.ultralytics.com/modes/export/
- Predict: `rect=True` (default) uses minimum-rectangle padding; `rect=False` always uses full `imgsz`. https://docs.ultralytics.com/modes/predict/
- No source quantifies the loss from 960 -> 416. Your measure (33 vs 4 person-sized boxes) is the evidence.

Recommendation:
- Train at the size you will run: `imgsz=416` (hand-held items fill a large part of a 416 frame, so small-object loss is limited; this is my inference, not a doc claim). Try 480 if FPS allows.
- Optionally `multi_scale=0.25` (train arg: random imgsz per batch by +/- fraction). https://docs.ultralytics.com/modes/train/
- Export OpenVINO with the same `imgsz`; do not feed a 960-trained model 416 frames.
- Validate at the deploy size: `model.val(imgsz=416, rect=False)`.

## 3. Domain gap TACO vs webcam; how many images
Finding:
- TACO: litter "in the wild" (woods, roads, beaches) per the repo; COCO-format annotations; repo is MIT, image licences not stated on that page. https://github.com/pedropro/TACO ; paper: 1500 images / 4784 annotations at publication, authors say satisfactory deployment needs much more data. https://arxiv.org/abs/2003.06975 (tacodataset.org unreachable from here).
- No source measures the TACO -> indoor webcam gap; it follows from the scene description (unverified as a measured number).
- Official tips: images "Must be representative of deployed environment"; vary lighting/angle/source; all instances in all images must be labelled (partial labelling "will not work"). https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/
- Official targets: >=1500 images and >=10000 instances per class (same page). Your ~2966 imgs over 2 classes with mixed-domain data is below this for the deploy domain.

Recommendation:
- Capture webcam frames of the real use: items in hand, plain background, motion blur, varied distance and lighting, several people/rooms. Aim for a few hundred labelled frames per class as a first batch (well under the 1500 target; treat as a lower bound to move the needle, my judgement), plus the negatives from section 1.
- Split by video/session, not by frame, to avoid near-duplicate leakage (Ultralytics: "keep near-duplicate groups entirely within one split", https://docs.ultralytics.com/guides/model-training-tips/).
- Oversample webcam frames in the train list (class-imbalance guide: repeat images in the train `.txt`, never in val/test). https://docs.ultralytics.com/guides/preprocessing_annotated_data/
- Label every paper/plastic instance in each frame, otherwise unlabelled items teach the model they are background.

## 4. Filters and two-stage (runtime, no retrain)
Predict args (defaults from https://docs.ultralytics.com/modes/predict/):
- `conf` 0.25: min confidence. Raise to 0.5-0.6 and tune on the holdout.
- `iou` 0.5: NMS IoU; lower removes more overlaps.
- `agnostic_nms` False: class-agnostic NMS, suppresses overlapping boxes of different classes (paper vs plastic double-boxes).
- `classes`: filter to class IDs. Use `classes=[0]` on a COCO model to get only `person`.
- `max_det` 300: cap boxes per image; set ~5.
- `imgsz`, `rect`: see section 2.
Ultralytics has no built-in area filter or person-suppression; these are a few lines of your own code (my recommendation, not a documented feature).

Recommendation (ordered by cost):
1. Area filter: drop boxes with area/frame > ~0.4 or < ~0.5% (tune on webcam holdout; thresholds are mine). Whole-torso and curtain boxes are the main FP mode.
2. Person mask: run a COCO `yolo11n.pt` with `classes=[0]` and drop paper/plastic boxes whose IoU with a person box, or whose centre inside it, is high. A hand-held item overlaps the person box, so use "box is >~70% of the person box area" rather than any overlap. Costs one extra n-model pass (~extra 30-50% latency at 416; unverified, measure in Kaggle/CPU benchmark).
3. Temporal vote: require detections in e.g. 3 of the last 5 frames. Ultralytics tracking gives IDs via `model.track(persist=True)` with `track_high_thresh`, `new_track_thresh`, `track_buffer`; set `new_track_thresh` high so flicker does not start tracks. https://docs.ultralytics.com/modes/track/ (a flat frame vote is simpler and has no tracker cost).
4. Class-agnostic NMS + `max_det`.
Caveat: these hide the symptom; they do not fix a model that gives 0.9 confidence to curtains.

## 5. Open-vocabulary verifiers
- YOLO-World (Ultralytics): `model.set_classes([...])`, no retrain, can be saved with a custom vocabulary; exports supported for `-worldv2` only; zero-shot COCO mAP50-95 37.4 (s) to 47.1 (x). The docs give no CPU latency; paper reports "35.4 AP with 52.0 FPS on V100" (GPU only). https://docs.ultralytics.com/models/yolo-world/ ; https://arxiv.org/abs/2401.17270
- YOLOE (Ultralytics): text/visual prompts, "close to closed-set YOLO speed" after export; zero-shot ~22-40 mAP on LVIS, weaker than a trained closed-set model; no absolute CPU numbers; `set_classes` needs a ~254 MB text encoder download. https://docs.ultralytics.com/models/yoloe/
- OWLv2: ViT-based, default processor size 960x960; HF docs give no latency. https://huggingface.co/docs/transformers/model_doc/owlv2 ; https://arxiv.org/abs/2306.09683. CPU speed: unverified, expected far below 8 FPS for a ViT at 960 (my inference).
- CLIP: model card says it "struggles ... fine grained classification and counting objects" and deployed use is "currently out of scope" without in-domain testing. https://github.com/openai/CLIP/blob/main/model-card.md . Paper: https://arxiv.org/abs/2103.00020. CPU crop-classifier latency on i7-7500U: unverified.

Recommendation:
- Not feasible as a per-frame second stage at ~8 FPS on the target CPU (no source shows otherwise; budget is already used by YOLO11s).
- Use offline in Kaggle (GPU) to pre-label webcam frames: YOLO-World/YOLOE with prompts like "sheet of paper", "plastic bottle", and negatives like "person", "curtain", "shirt"; keep boxes where the prompt score and your current model agree, then hand-review. Auto-labels are noisy (zero-shot mAP above); review before training.
- CLIP only as an occasional (every Nth frame, or on first sighting of a track) gate if a run-time check is still needed; benchmark first.

## 6. Small-data training (official docs)
- Pretrained weights: `model=yolo11s.pt` starts from COCO; `pretrained=True` default. https://docs.ultralytics.com/guides/model-training-tips/
- Freeze: `freeze=10` for small dataset in a similar domain ("Preserves backbone features"); `freeze=23` for very small ("Only the detection head trains"); compare val mAP to choose. Domain here is not similar, so try `freeze=10` against `freeze=0` as an A/B. https://docs.ultralytics.com/guides/finetuning-guide/ (layer indices are for the guide's model; check against YOLO11 head index, unverified).
- Epochs: start at 300 and shorten if overfitting early; use `patience`. https://docs.ultralytics.com/guides/model-training-tips/
- Augmentation: start small; match production; HSV defaults beneficial; `close_mosaic=10` default; mosaic ok only if label meaning survives. https://docs.ultralytics.com/guides/yolo-data-augmentation/
- Motion blur is not a default; add via `augmentations=[A.OneOf([A.MotionBlur(blur_limit=7), A.MedianBlur(blur_limit=7), A.GaussianBlur(blur_limit=7)], p=0.3)]` (needs albumentations; passing it replaces the default Albumentations set). Same guide. Relevant to the blurred-white-sheet FP.
- Class imbalance: collect more rare-class data; repeat rare images in train list; `cls_pw` weights cls loss by inverse frequency; rebalance train only. https://docs.ultralytics.com/guides/preprocessing_annotated_data/
- Tuning on short runs is "rarely optimal"; tune under full-training settings. https://docs.ultralytics.com/guides/hyperparameter-tuning/
- Model size: scale up only if val plateaus (fine-tuning guide). With an 8 FPS budget, stay on 11s.
- imgsz: guide suggests 1280 for small objects; irrelevant here, deployment sets the size.

## 7. Public datasets (paper / plastic, indoor or hand-held)
| Dataset | Size | Licence | Format | Fit |
|---|---|---|---|---|
| TACO https://github.com/pedropro/TACO | 1500 imgs / 4784 anns at paper time, grows via unofficial batches | repo MIT; image licence not on page (unverified) | COCO json | Already used; ground litter, outdoor |
| TrashNet https://github.com/garythung/trashnet | 2527 imgs; paper 594, plastic 482, cardboard 403 | MIT (repo) | folders, classification only | Single object on white poster board, 512x384; plain background resembles webcam but needs boxes; use whole-image box or auto-label |
| Re-annotated TrashNet (YOLO seg) https://data.mendeley.com/datasets/f6y37w8hxb/1 | 2527 imgs, 6 classes | CC BY 4.0 (search snippet; page not fetched, unverified) | YOLO seg polygons | Same images with masks; convert to boxes |
| YOLO bottles in diverse backgrounds https://data.mendeley.com/datasets/tksn2jrckf/1 | 548 imgs; plastic_bottle, tetra_pak | CC BY 4.0 | YOLO txt | Includes indoor scenes; bottles only, no paper |
| Mendeley Trash Detection https://data.mendeley.com/datasets/z732f9pwxt/1 | count not stated; 7 classes incl. PAPER, PLASTIC | CC BY 4.0 | YOLO txt | Capture conditions not stated; check before use |
| PlasticVision-BD https://data.mendeley.com/datasets/wsxmhf8sgv/2 | ~6356 imgs reported by a third-party repo (unverified) | CC BY 4.0 | boxes | Plastic only (bottle, cup, packet...); backgrounds unchecked |
| ZeroWaste https://github.com/dbash/zerowaste ; https://arxiv.org/abs/2106.02740 | 3002/572/929 seg train/val/test | CC BY-NC 4.0 (authors) | COCO | Conveyor belt, industrial; poor fit and non-commercial |
| Roboflow Universe "paper and plastic detection" https://universe.roboflow.com/methods-of-research-final-project/paper-and-plastic-detection | ~5548 imgs (search snippet; page returned 403, unverified) | unverified | YOLO export | Same two classes; check image style and licence on the page |
| Waste dataset index https://github.com/AgaMiko/waste-datasets-review | list | per dataset | varies | Starting point to find more; not fetched in detail |

Recommendation: none is a drop-in webcam set. Best fit is your own frames; use TrashNet (plain background) with boxes as a mid-size supplement only after checking that labelling matches yours, and mix at a controlled ratio. Check licence per dataset before redistribution.

## 8. Measuring false positives in Kaggle
Finding:
- Summary P/R in Ultralytics are reported at the confidence maximising F1, not at your deploy `conf`. https://docs.ultralytics.com/guides/yolo-performance-metrics/
- Confusion matrix background column counts detections that match no object (FPs); there are no true negatives. Same page.
- Val `conf` default 0.001 (good for mAP); raising it lowers mAP. Val `iou` 0.7; `rect=True` default adds padding that can differ from predict, use `rect=False`. https://docs.ultralytics.com/modes/val/
- Background images in val are included in metrics (maintainer, https://github.com/ultralytics/ultralytics/issues/3228, via search snippet; not fetched).

Recommendation (own metric, a few lines of Python in the notebook):
1. Build `webcam_holdout/` from different sessions/people than train: labelled in-hand frames, plus `bg_only/` with empty labels.
2. For `bg_only`: run `model.predict(source=bg_only, conf=C, imgsz=416, rect=False)`; report FP/img = total boxes / n_images, and % images with >=1 box, at C in {0.25, 0.4, 0.5, 0.6}. Target: near 0 at deploy conf.
3. For the labelled holdout: `model.val(data=holdout.yaml, imgsz=416, conf=0.001, rect=False)` for mAP; then precision and recall at the deploy conf from your own match loop (IoU 0.5).
4. Save BoxP/BoxR/BoxF1 curves and the confusion matrix; read the background column.
5. Compare A/B runs on the same holdout: baseline (960-trained at 416), 416-trained, +negatives, +freeze.
6. Do not tune conf or select checkpoints on the holdout used for the final number; keep a second unseen set.

## Proposed next steps in Kaggle
- [ ] 1. Build `webcam_holdout/` and `bg_only/` sets; write the FP/img script (section 8). Score best_v2.pt at 416 and 960 for a baseline.
- [ ] 2. Record 5-10 short webcam videos; sample frames (stride, dedupe); label in-hand paper/plastic; add empty-label hard negatives (people, curtains, shirts, white sheets).
- [ ] 3. Auto-label with YOLO-World/YOLOE on GPU, human review, merge into `taco_pp_plus`; keep backgrounds ~10-15%; delete `*.cache`.
- [ ] 4. Retrain `yolo11s` at `imgsz=416`, try `multi_scale=0.25`, `freeze=10` vs `0`, motion-blur `augmentations`, `patience`, split by session.
- [ ] 5. Export OpenVINO at `imgsz=416`; check the FP/img and mAP at 416 against the baseline.
- [ ] 6. Add runtime guards to the demo: person mask via COCO yolo11n, area filter, `agnostic_nms`, N-of-M frame vote; measure FPS on the i7-7500U.
- [ ] 7. Pick deploy `conf` from the holdout P/R curves, not from val at 0.001.
- [ ] 8. If FPs persist, add mined false positives from the holdout as new negatives and repeat (hard-negative loop).
