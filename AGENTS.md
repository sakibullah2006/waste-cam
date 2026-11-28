# Rules

- Never add Claude as a co-author. No `Co-Authored-By: Claude ...` trailer in commit messages, and no "Generated with Claude Code" line in PR descriptions.
- Always run model training and evaluation (and any dataset-heavy or GPU job) in Kaggle, never on this machine. It has no GPU, and `.venv` is CPU-only torch.
  - Put the work in `notebook/garbage-model-kaggle.ipynb` (or a new notebook beside it), then ask the user to run it on Kaggle, or use the `kaggle` CLI if it is set up. Do not run `yolo train`, `YOLO.train` or `YOLO.val` locally.
  - Take metrics only from Kaggle output the user pastes back. Do not report local numbers as evaluation results.
  - Local runs are limited to the webcam demos (`run.py`, `run_gpu.py`) and quick sanity checks that the weights load.
