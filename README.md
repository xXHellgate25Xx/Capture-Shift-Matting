# Capture Shift in Real-Time Video Matting

Code for the paper *Capture Shift in Real-Time Video Matting: A Robustness Benchmark and a
Fine-Tuning Control for Test-Time Updates* (Tam Do-Minh, Tuan-Anh Tran, Khuong Nguyen-An;
submitted to Computer Vision and Image Understanding).

The paper does two things:

1. **A capture-shift benchmark.** Calibrated ladders of horizontal blur, Gaussian noise, JPEG
   (4:4:4 and 4:2:0) and H.264 (4:4:4 and 4:2:0) degrade VideoMatte240K composites in four
   steps. Six released models are tested: RVM (MobileNetV3, ResNet-50), MODNet, VMFormer,
   BGMv2 and MatAnyone. Blur is scored in two ways: against the blurred alpha (Task 1,
   image-consistent matting) and against the sharp alpha (Task 2, scene-alpha recovery).
2. **A fine-tuning control for test-time updates.** Two label-free updates inside RVM's
   recurrent decoder (GRU-TTT, Pixel-TTT) and MODNet's online sub-objective consistency (SOC)
   are tested against controls that move the same weights without the learning signal, and
   against *fitted bases*: the same models fine-tuned on their own training data.

This repository holds every script that produced the paper's numbers, the metadata needed to
rebuild the ladders, and the decision-rule code. Images are not redistributed (see
[Data](#data)).

## Licence

GPL-3.0 (see `LICENSE`). The code builds on [RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting)
(GPL-3.0): it imports RVM's model and metrics and drives RVM's compositing script. Third-party
models are not included; `NOTICE.md` lists their licences. MatAnyone's code (S-Lab License
1.0, non-commercial) is never copied into this repository; the runner only calls a separate
clone of it.

## Layout

```
rvm_ttt/      GRU-TTT (ttt_inplace.py), Pixel-TTT (ttt_perpixel.py), online BatchNorm (bn_adapt.py),
              the first additive design (ttt_convgru.py) and self-tests
tier_a/       benchmark and experiment scripts (run from inside this folder)
  build_spectrum.py, grade_backgrounds.py, bg_features.py   clean composites (via RVM's generator)
  apply_capture_shift.py, capture_codec.py                   calibrated ladders (blur, noise, JPEG, H.264)
  validate_spectrum.py                                       axis check, shared scoring helpers
  prepare_training_data.py, train_ttt.py, train_aug.py       training data, TTT heads, fitted / augmented RVM
  sweep_inner_lr.py                                          pilot choice of the inner learning rate
  run_arms.py, replay_arms.py                                RVM updates and their controls
  run_stock_models.py                                        Part I: the six stock models
  modnet_part2.py                                            MODNet: fitted bases, online SOC and controls
  rescore_blur.py                                            Task-1 rescoring against the blurred alpha
  bench_cost.py, bench_measure.py                            latency, memory, fps
  reproduce_rvm_lr.py                                        parity check against RVM's published numbers
  webcam_prepare.py                                          real webcam clips (qualitative figure)
  run_s31.ps1 ... run_s35_webcam.ps1                         the exact command chains of the revision runs
  *.json, reference_features.npy                             partition, grading, calibrated levels
analysis/     tables and statistics (s2_tables.py, s2_latex.py, s32_full.py, s33_h264.py), measurements
              and figures (s24_*, s25_*, s35_*, figures/)
data/
  backgrounds/  the 240 staged backgrounds (Flickr id, page, licence, author; no images), downloader
  manifests/    manifests of every clean set and ladder (clip ids, levels, parameters; no images)
patches/      a one-line NumPy fix to RVM's evaluate_lr.py
```

Docstrings refer to dated entries of the authors' lab notebook ("tasks.md 2026-12-03"); the
notebook is not part of the release, but each script's docstring states what it does.

## Setup

1. **RVM, with this repository on top.**
   ```bash
   git clone https://github.com/PeterL1n/RobustVideoMatting.git
   cd RobustVideoMatting
   git checkout 53d74c6                     # the commit we used
   git apply /path/to/Capture-Shift-Matting/patches/rvm_evaluate_lr.patch
   cp -r /path/to/Capture-Shift-Matting/rvm_ttt /path/to/Capture-Shift-Matting/tier_a .
   ```
   Download `rvm_mobilenetv3.pth` and `rvm_resnet50.pth` from RVM's v1.0.0 release into the
   RVM folder.
2. **Python.** Python 3.11 or later, PyTorch with CUDA (we used PyTorch 2.13 with CUDA 13.0 on an
   RTX 5070 Ti Laptop GPU), NumPy 1.26, OpenCV, Pillow, matplotlib, and RVM's
   `requirements_inference.txt`. FFmpeg (with libx264) and ffprobe must
   be on `PATH` for the H.264 ladders and the webcam clips.
3. **The other models,** each cloned separately with its released weights:
   [MODNet](https://github.com/ZHKKKe/MODNet) (`modnet_webcam_portrait_matting.ckpt`),
   [VMFormer](https://github.com/SHI-Labs/VMFormer) (`512x288_mv3_vmformer.pth`),
   [BackgroundMattingV2](https://github.com/PeterL1n/BackgroundMattingV2) (`pytorch_mobilenetv2.pth`),
   [MatAnyone](https://github.com/pq-yang/MatAnyone) (`matanyone.pth`). The runners take
   `--repo` / `--ckpt` (or `--modnet-repo` / `--modnet-ckpt`).

Every script has `--help`. Several defaults point to the authors' Windows folders
(`D:\Bach_Khoa\Thac_si\...`); pass your own paths, and edit `$D` and `$T` at the top of the
`run_s3*.ps1` chains.

## Data

- **Foregrounds:** VideoMatte240K, JPEG SD (from the BGMv2 authors). `tier_a/foreground_partition.json`
  fixes which clips are held out from all training.
- **Backgrounds:** photographs from the Typical Conference Backgrounds (TCB) collection
  (Do-Minh et al., ISDS 2024), crawled from Flickr. Most are "all rights reserved", so we
  redistribute neither the photographs nor any composite built from them.
  `data/backgrounds/benchmark_backgrounds.csv` lists all 240 staged background files (120 for
  `tier_a_sd`, 120 for `tier_h_sd`; 234 distinct photos): the Flickr photo id and short link, the
  exact file the crawl saved (TCB member name), its md5 and size, a 16x9 grey thumbnail of it, the
  licence and author as Flickr reported them on 2026-12-12, and the clips that use it.
  `data/backgrounds/download_backgrounds.py` (standard library; Pillow for the check; no API key)
  fetches each file from Flickr, checks it against the thumbnail and writes it under its staged
  name; `build_spectrum.py --staged-backgrounds` then rebuilds the clean composites.
  **The rebuilt composites are close to ours, not identical.** Flickr re-encodes its files and
  serves some only at 1024 px, so just 31 of the 240 downloads matched our md5. Against the
  background frames of our own composites at 512x288, the 137 photos the results use that Flickr
  still serves as we used them differ by 0.7 grey levels on average (at most 2.3 of 255). Three
  photos that Flickr now serves upright are turned back by the script.
- **Licences** of the 143 photos the results use (120 for Pool A and the pilot, 24 for set H, one
  shared): 119 "all rights reserved", 9 CC BY-NC-ND, 6 CC BY, 2 CC BY-NC-SA, 2 CC BY-NC, and 5 gone
  from Flickr. One more (photo 22439542856, Pool A clip 0024) has been replaced on Flickr by an
  edited version, which the script reports as DIFFERENT. The six clips that use these photos
  (Pool A 0022, 0024, 0030, 0062, 0087; set H 0095) cannot be rebuilt as we used them.
- **Manifests:** `data/manifests/` holds the manifest of every clean set (`tier_a_sd`: 120 clips =
  24 foregrounds x 5 background bands; `tier_h_sd`: 24 held-out foregrounds) and of every ladder
  (`tier_a_capture`: the 24 Tier-A clips; `full_capture`: all 114 evaluation clips, "Pool A";
  `tier_h_capture`: set H, one clip per foreground). Each lists the source clip, level and
  degradation parameter of every clip-variant.
- **Webcam clips** (Section 8 of the paper) show one of the authors and are not released.

## Reproducing the paper

All commands run from `RobustVideoMatting/tier_a`. `$D` is a data folder.

1. **Backgrounds and clean composites** (`tier_a_sd`, `tier_h_sd`; 512x288, 100 frames per clip):
   ```
   python ../data/backgrounds/download_backgrounds.py --out $D/backgrounds_staged
   python build_spectrum.py --staged-backgrounds $D/backgrounds_staged/tier_a_sd \
       --videomatte <VideoMatte240K_JPEG_SD.tar> --out $D/tier_a_sd --resize 512 288
   python build_spectrum.py --staged-backgrounds $D/backgrounds_staged/tier_h_sd \
       --videomatte <VideoMatte240K_JPEG_SD.tar> --out $D/tier_h_sd --resize 512 288 \
       --foreground-pool heldout_unused --seed 1
   ```
   (With the full TCB category archives, `--tcb-dir <archives>` replaces `--staged-backgrounds`
   and draws the same files: the staging is seeded by `--seed`.)
2. **Ladders.** The calibrated parameters are in `capture_levels.json` (blur, noise, JPEG) and
   `capture_levels_h264.json` (H.264); re-running `--mode calibrate` re-derives them.
   ```
   python apply_capture_shift.py --mode apply --spectrum $D/tier_a_sd --out $D/tier_a_capture \
       --conditions noise,blur,jpeg,jpeg420
   python apply_capture_shift.py --mode apply --spectrum $D/tier_a_sd --out $D/full_capture \
       --conditions blur,noise,jpeg,jpeg420 --eval-clips 0
   python apply_capture_shift.py --mode apply --spectrum $D/tier_h_sd --out $D/tier_h_capture \
       --conditions blur --select one-per-foreground
   python apply_capture_shift.py --mode apply --spectrum $D/tier_h_sd --out $D/tier_h_capture \
       --conditions h264,h264_420 --levels capture_levels_h264.json --select one-per-foreground
   ```
3. **Part I** (six stock models): `run_stock_models.py` per model and ladder, then
   `rescore_blur.py` for Task 1. `run_s32.ps1` (Pool A) and `run_s33.ps1` (H.264) are the exact
   chains.
4. **Part II** (updates and controls): `run_arms.py` for GRU-TTT and Pixel-TTT,
   `modnet_part2.py --mode ladder` for online SOC, each followed by `rescore_blur.py`.
   `run_s31.ps1`, `run_s33.ps1` and `run_s34a.ps1` show the flags. The trained heads and fitted
   bases are release assets (below).
5. **Cost:** `bench_cost.py` (Table 7 used `--rounds 6 --warmup 200 --locked-mhz 1600` with the
   SM clock locked by `nvidia-smi -lgc 1600,1600`).
6. **Tables and statistics:** `analysis/s2_tables.py --root $D` then `analysis/s2_latex.py`
   (Tier A, H, Part II), `analysis/s32_full.py` (Pool A, Table 2), `analysis/s33_h264.py`
   (H.264). Figures: `analysis/figures/*.py`, `analysis/s25_*.py`.

Online SOC is not bit-exact between runs (the GPU backward pass is nondeterministic); the paper
reports the size of this variation. Every other arm reproduces its per-clip errors exactly on the
same machine.

## Release assets

The trained weights and the raw results are attached as two zip files to the
[v1.0 release](https://github.com/xXHellgate25Xx/Capture-Shift-Matting/releases/tag/v1.0).
Unzip both at the root of this repository: `results.zip` unpacks into `results/` and
`analysis_outputs/`, `checkpoints.zip` into `checkpoints/`.

- **`results.zip`** (24 MB) holds the per-clip errors behind every table and figure in the paper,
  one JSON file per model, ladder and set, plus the outputs of the analysis scripts.
- **`checkpoints.zip`** (145 MB) holds every model we trained or fitted: the GRU-TTT heads (on
  stock MobileNetV3 with three seeds, on ResNet-50, on the fitted RVM, and trained jointly), the
  Pixel-TTT heads, the fitted and the jointly trained RVM, the blur-augmented decoder, and the
  three fitted MODNet bases (fit-1 to fit-3), with their training logs.

Each zip includes a manifest listing the sha256 of every file in it, and each result JSON records
the sha256 of the checkpoint that produced it, so you can check that a result and its weights
belong together.

<!--
## Citation

TODO(authors): add the reference once the paper is accepted.
-->
