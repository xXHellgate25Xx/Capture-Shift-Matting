# Third-party code and models

This repository contains only the authors' code. It works with, but does not include:

| Project | Licence | How it is used here |
|---|---|---|
| [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) (RVM) | GPL-3.0 | Base model, metrics (`evaluation/`) and compositing script; this code is laid over an RVM checkout. `patches/rvm_evaluate_lr.patch` changes one line (`np.int` -> `int`) for NumPy >= 1.24. |
| [MODNet](https://github.com/ZHKKKe/MODNet) | Apache-2.0 | Loaded from a separate clone by `run_stock_models.py` and `modnet_part2.py`; the fitted bases are fine-tuned copies of its weights. |
| [VMFormer](https://github.com/SHI-Labs/VMFormer) | MIT | Loaded from a separate clone by `run_stock_models.py`. |
| [BackgroundMattingV2](https://github.com/PeterL1n/BackgroundMattingV2) | MIT | Loaded from a separate clone by `run_stock_models.py`. |
| [MatAnyone](https://github.com/pq-yang/MatAnyone) | S-Lab License 1.0 (non-commercial) | Loaded from a separate clone by `run_stock_models.py`; none of its code is copied here. |
| VideoMatte240K | see the BGMv2 project | Foreground clips; not redistributed. |
| TCB backgrounds (Flickr) | per photo, see `data/backgrounds/` | Not redistributed. |
