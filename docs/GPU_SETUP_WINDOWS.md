# Run waste-cam on an NVIDIA GPU (Windows)

For NVIDIA GPUs only. `run_gpu.py` loads a `.pt` file and runs FP16 on CUDA.
`run.py` is the CPU/OpenVINO version.

## 1. NVIDIA driver
Install the latest driver from nvidia.com, then check in PowerShell:
```powershell
nvidia-smi
```
It should list your GPU. The CUDA Toolkit is not needed; the PyTorch wheels bundle it.

## 2. Python
Install Python 3.10, 3.11 or 3.12 from python.org. Tick "Add to PATH".

## 3. Copy the project
Copy only `run_gpu.py` and one weights file (e.g. `weights/best_v2.pt`). Skip `.venv`, `dataset/` and the OpenVINO folder.

## 4. venv and CUDA PyTorch
Do not use `uv sync`: `pyproject.toml` pins the CPU-only torch wheels.
```powershell
cd path\to\waste-cam
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install ultralytics opencv-python
```
- Install torch first, or ultralytics may pull in a CPU-only torch.
- If `cu126` fails, try `cu124` or `cu121`.

## 5. Check CUDA
```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Must print `True` and the GPU name. If `False`, you have CPU torch:
`pip uninstall torch torchvision`, then redo step 4.

## 6. Run
```powershell
python run_gpu.py --imgsz 640 --weights weights/best_v2.pt
python run_gpu.py --imgsz 960   # training resolution, best accuracy
python run_gpu.py --cam 1       # Windows camera indices differ from Linux
```
Press `q` to quit.

## Notes
- The first frame is slow while CUDA warms up.
- Virtual cameras (DroidCam etc.) take extra indices; try `--cam 1` or `--cam 2` if the camera won't open.
- Untested on Windows. The CUDA wheel version may need adjusting for your driver.
