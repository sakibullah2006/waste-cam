# Data sources

Step 1 of [PLAN_ESP32_ROBOT.md](PLAN_ESP32_ROBOT.md). Found 2026-12-08 by web search. "Unverified" means seen only in a search snippet; check on the source page before use.

## ESP32-CAM / OV2640 data

| Name | URL | Size | Licence | Labels | Status |
|---|---|---|---|---|---|
| apprebot (EquitProyect) | https://universe.roboflow.com/equitproyect/apprebot-djoc0 | 671 images | Listed as open source; exact licence unverified (page returned 403 to the fetch tool) | Boxes: PET bottle, metal can, Tetrapak. Captured with ESP32-CAM OV2640, top-down view inside a bin | Only real ESP32 waste set found. Check licence in browser, then use via Roboflow export. Top-down view differs from the robot's low view, so use for the sensor look, not scene layout |
| esp32-cam (maryk) | https://universe.roboflow.com/maryk/esp32-cam-9ojb1-blibj | 1495 images | Unverified | Cars, dogs, houses, persons, trees | Possible sensor-look negatives (persons, indoor). Check licence and whether images came from an ESP32 |
| esp32-cam (pracainzynierska) | https://universe.roboflow.com/pracainzynierska/esp32-cam | 86 images | Unverified | Persons | Too small; person negatives only |

No CC BY waste set captured with an ESP32-CAM was found. The 320x240 degradation pipeline carries most of the ESP32 look.

## Paper / plastic (positives)

| Name | URL | Size | Licence | Labels |
|---|---|---|---|---|
| TACO | already used in this repo | ~1.5k images | CC BY 4.0 (per TACO project; verify) | Boxes |
| CNN: Waste Classification (Nnamoko et al., Mendeley doi 10.17632/n3gtgm9jxj.3) | https://www.kaggle.com/datasets/sujaykapadnis/cnn-waste-classification-image-dataset | Unverified | CC BY 4.0 | Image-level class only; needs auto-boxes |
| Multi-Class-Waste-Image-Classification-Dataset | https://huggingface.co/datasets/Kishore2412/Multi-Class-Waste-Image-Classification-Dataset | Unverified | cc-by-2.5 (HF tag) | Image-level class only |
| Other CC BY sets (ETID-v2, SpectralWaste, CODD) | https://github.com/AgaMiko/waste-datasets-review | n/a | CC BY 4.0 per review list | Mostly not paper/plastic on floors; low priority |

Excluded: Kaggle "Waste Classification data" v1/v2 (CC BY-SA 4.0, share-alike), and Roboflow general garbage sets until their licences are read (Trash Detection, garbage_detection, Total Garbage Dataset).

## Look-alike negatives

Open Images V7 via `fiftyone.zoo` (`open-images-v7`, `classes=[...]`, `label_types=["detections"]`). Do not download the full set (~561 GB). Class names to check in the notebook: `Human leg`, `Human foot`, `Footwear`, `Human hand`, `Human arm`, `Human face`, `Jeans`, `Trousers`, `Clothing`, `Carpet`, `Curtain`. Licence: annotations CC BY 4.0, images mostly CC BY 2.0 (from memory, unverified). Check at https://storage.googleapis.com/openimages/web/factsfigures_v7.html before publishing.

ADE20K indoor floors: availability in a Kaggle notebook not checked.

## Next
- Open the three Roboflow pages in a browser and fill in licences (the fetch tool gets 403).
- Verify sizes and licences marked unverified inside `notebook/data-build.ipynb`; skip any source with no clear licence.
