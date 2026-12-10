# Guide: running the paper/plastic detector (`best_s_f0.pt`)

Written for a teammate who has not seen this project. It covers what the model is, how to set it up, how to run it on an ESP32-CAM or any video, what every setting does, and what to do when it misbehaves. Training history and scores: [PLAN_ESP32_ROBOT.md](PLAN_ESP32_ROBOT.md).

## 1. What you have
- **Model:** `best_s_f0.pt`, YOLO11s (Ultralytics), 18 MB. Two classes: `0 = paper`, `1 = plastic`.
- **Trained for:** 320x240 images that look like an ESP32-CAM (OV2640): small, blurry, noisy, heavily JPEG-compressed. Always run it at `--imgsz 320`. A larger size makes it worse, not better.
- **Status:** a work in progress. All scores come from simulated images, **not the real robot camera**. Treat the first real-camera run as a test, not a result.

Scores on the simulated test split (263 images), at the settings you choose with `--conf`:

| `--conf` | precision | recall | false boxes per empty image |
|---|---|---|---|
| 0.25 | 0.54 | 0.31 | 0.22 |
| 0.4 (default) | 0.64 | 0.23 | 0.11 |
| 0.5 | 0.72 | 0.20 | 0.07 |
| 0.6 | 0.79 | 0.15 | 0.05 |

Higher `--conf` gives fewer wrong boxes but misses more objects. Recall is low at every setting, so expect it to miss things, especially small ones.

## 2. Requirements
| need | detail |
|---|---|
| Python | 3.10 to 3.12 (tested on 3.10.12) |
| Install tool | [uv](https://docs.astral.sh/uv/) |
| OS | Linux tested. Windows works for `run_gpu.py` (see below). |
| CPU | Any x86 CPU. Tested on an i7-7500U: about 9 fps with guards, 14 fps without. |
| Internet | Needed once, for the first run (see "Person model" below) and for `uv sync`. |
| Camera | ESP32-CAM, a webcam, or a video file. |

## 3. Set up
```bash
git clone https://github.com/sakibullah2006/waste-cam.git && cd waste-cam
uv sync            # CPU-only torch, ultralytics, openvino, opencv
```

### Get the weights
`weights/*.pt` is git-ignored (only the old `best_v1.pt`/`best_v2.pt` are in git), so the clone does not include `best_s_f0.pt`. Either:
- copy `best_s_f0.pt` from whoever trained it into `weights/best_s_f0.pt`, or
- download it (needs the `sakibullah1210` Kaggle login in `~/.kaggle/kaggle.json`, because the dataset is private):
  ```bash
  kaggle datasets download sakibullah1210/train-320-weights -f best_s_f0.pt -p weights --unzip
  ```

Check it is the right file (size 19,137,498 bytes, SHA-1 `b0b2142ef63293bfb1bc5dbd2c8d87d0eb581d30`):
```bash
sha1sum weights/best_s_f0.pt
```

### Person model (used by the guards)
The guards load a second small model, `yolo11n.pt`, to find people. It is not in the repo. On the first run with guards, Ultralytics downloads it into the current folder, so you need internet once. To avoid the download, copy `yolo11n.pt` into the folder you run from, or run with `--no-guards`.

### First run exports OpenVINO
`run.py` converts the weights once to `weights/best_s_f0_320_openvino_model/` (about a minute) and reuses it. The folder name includes the image size, so a different `--imgsz` makes a new export. Delete the folder to force a re-export (for example after replacing the weights file).

## 4. Run
`run.py` and `run_gpu.py` already default to `weights/best_s_f0.pt`, `--imgsz 320`, `--conf 0.4`. Press `q` in the window to quit.

```bash
uv run run.py --cam http://<esp-ip>:81/stream   # ESP32-CAM
uv run run.py --cam 0                           # laptop webcam (list: ls /dev/video*)
uv run run.py --cam path/to/video.mp4           # video file
uv run run.py --no-guards                       # raw model output, no filters
```

The window shows green boxes with `paper`/`plastic` and a confidence, plus an FPS counter. `(no guards)` appears in the counter when guards are off.

**Video files are not processed frame by frame.** The reader always jumps to the newest frame so that a live stream never lags. On a file this skips most frames. To test on a video, convert it first (section 7) and expect the same skipping.

### On an NVIDIA GPU
`run_gpu.py` takes the same flags and runs FP16 on CUDA. It needs a CUDA build of PyTorch, not the CPU wheels that `uv sync` installs. Setup: [GPU_SETUP_WINDOWS.md](GPU_SETUP_WINDOWS.md). That page says to copy only `run_gpu.py` and a weights file; since the guards were added you must also copy `guards.py`.

## 5. The ESP32-CAM side
The repo has no camera firmware. These settings come from the standard Arduino `CameraWebServer` example, which serves the stream on port 81 at `/stream`. **If you use different firmware, check these against it.**
- **Stream URL:** `http://<esp-ip>:81/stream` (MJPEG). Find the IP in the serial monitor or your router. Open the URL in a browser first to confirm it works.
- **Frame size:** set to **QVGA (320x240)**. The model was trained on this size. Higher resolutions are resized down by `run.py`, which can hide small objects.
- **JPEG quality:** the training images used JPEG quality 10 to 30 (Python scale, higher = better). On the ESP32, a *lower* number means better quality, so do not set the extreme best quality and expect a gain.
- **Network:** the laptop and the camera must be on the same Wi-Fi. A weak signal gives dropped frames.
- **Stream drops:** the reader does not reconnect. If the stream stops, restart the script.

## 6. Settings (all optional)
Flags for `run.py` and `run_gpu.py`:

| flag | default | what it does |
|---|---|---|
| `--weights` | `weights/best_s_f0.pt` | Weights file. |
| `--cam` | `0` | Camera index, video file path, or ESP32 stream URL. |
| `--imgsz` | `320` | Input size. Keep 320. |
| `--conf` | `0.4` | Minimum confidence. See the table in section 1. Try 0.25 if it misses too much, 0.5 or 0.6 if it draws too many wrong boxes. |
| `--no-guards` | off | Turns off every filter below and shows raw model output. |
| `--floor-y` | `0.35` | Drops a box whose bottom edge is above this fraction of the frame height (0.35 = top 35% ignored). Meant for a robot looking at the floor. Set `0` to turn off. Tune it from one real frame. |
| `--min-frames` | `3` | A tracked object is drawn only after this many frames. Cuts flicker, but a new object appears two frames late. |
| `--person-model` | `yolo11n.pt` | Model that finds people. |
| `--person-overlap` | `0.6` | Drops a box if this share of it lies inside a person box. It also drops real objects held in a hand; `0.9` drops fewer. |
| `--min-area`, `--max-area` | `0.001`, `0.5` | Smallest and largest box, as a fraction of the frame. |

At most 5 boxes are drawn per frame (fixed in `guards.py`).

### Guards in short
The guards exist to remove false boxes on skin, clothes and floors. They also remove real detections: in tests on video of a person holding things, the person filter and the 3-frame rule dropped many correct boxes. If an object you can see is not boxed, run with `--no-guards` first. If it appears, a guard dropped it; then raise `--person-overlap`, lower `--min-frames`, or set `--floor-y 0`.

## 7. Make a test video look like the ESP32 stream
```bash
uv run prep_video.py in.mp4 esp32.mp4                  # 320x240, 15 fps, JPEG q20, grey-padded to 4:3
uv run prep_video.py long.mp4 out.mp4 --chunk 60       # also split into 60 s clips: out_000.mp4, out_001.mp4, ...
```
This does not add the blur and noise that the training images had, so it is only roughly like the real camera.

## 8. Record real robot frames (for retraining)
```bash
uv run capture.py --session hall_day --cam http://<esp-ip>:81/stream
```
Saves one frame every 3 seconds to `data/robot/hall_day/` (`--every` changes the gap; near-duplicates are skipped). Ctrl+C stops it.
- Use one session name per room and lighting condition.
- Include places with no paper or plastic. Those frames teach the model what not to box.
- Retraining is done on Kaggle, not on this machine: upload `data/robot/` as the private dataset `sakibullah1210/robot-frames`, then run the `auto-label-robot` and `train-robot` kernels ([notebook/autolabel-push/](../notebook/autolabel-push/), [notebook/train-robot-push/](../notebook/train-robot-push/)). Both are written but have never been run.

## 9. Troubleshooting
| symptom | cause and fix |
|---|---|
| `cannot open camera ...` | Wrong index or URL, or the camera is unreachable. Open the stream URL in a browser. For a webcam, try `--cam 1` or `2`. |
| Hangs or errors on first run, offline | The guards need to download `yolo11n.pt`. Connect once, copy the file in, or use `--no-guards`. |
| Boxes on skin, clothes or the floor | Raise `--conf` to 0.5 or 0.6. Check that guards are on. Check that the frame size is 320x240. |
| Nothing detected | Run `--no-guards`; lower `--conf` to 0.25. Objects are small at 320x240, so move closer. |
| Boxes appear late or flicker | `--min-frames` (default 3). Lower to 1 or 2. |
| Very slow | CPU only does about 9 fps with guards. Use `--no-guards`, or `run_gpu.py` on an NVIDIA GPU. |
| Stream stops | Wi-Fi drop. Restart the script. |
| Logo or text boxed as plastic | Known on internet video. Not expected on a robot view. |
| Old results after replacing weights | Delete `weights/best_s_f0_320_openvino_model/` so it re-exports. |

## 10. Known limits
- Scores are from simulated images. The real camera has not been tested.
- Recall is low (about 0.23 at conf 0.4). It will miss objects.
- The guard defaults (`--floor-y`, `--person-overlap`, `--min-frames`) are untested on the robot and may need tuning.
- The retraining pipeline for robot frames exists but has not been run.
