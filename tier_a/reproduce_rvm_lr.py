"""Reproduce stock RVM's published 512x288 VideoMatte240K numbers, and cross-check our metrics.

WHY
    Every spectrum number in this programme is stock RVM run through `convert_video` and scored
    by `validate_spectrum.score`. Neither had been checked against RVM's published results.
    This runs the public checkpoint on RVM's own composited test set (videomatte_512x288.tar)
    and scores it with RVM's own metric classes from `evaluation/evaluate_lr.py`, against
    Table 1 of the RVM paper (arXiv 2108.11515).

    It also scores the same predictions with `validate_spectrum.score`, which uses the GPU
    metrics of `evaluation/evaluate_hr.py`. The two must agree per clip. If they do not, every
    spectrum number carries the discrepancy, and that outranks the paper comparison.

PRE-REGISTERED READING (tasks.md, 2026-10-03)
    REPRODUCED      pha MAD and pha dtSSD both within +/-5% of the paper (6.08 and 1.36).
    NOT REPRODUCED  otherwise. Diagnose the stated difference; do not tune settings to match.
    CROSS-CHECK     fails if any clip's MAD or dtSSD differs by more than 0.1% relative.

CONVENTIONS, stated before the run
    - `evaluate_lr.py` records dtSSD = 0 at frame 0, and its xlsx averages every entry. The
      paper comparison uses that convention; the frame-0-excluded value is reported alongside.
    - `score()` excludes frame 0 from dtSSD, so the cross-check compares it with the
      official per-clip mean over frames 1.. only. Comparing it with the other convention
      would show a spurious ~1% disagreement.
    - The official per-frame loop is mirrored line for line (`official_clip`) rather than run
      through the CLI, because the CLI writes only an xlsx and the cross-check needs per-clip
      numbers in the same run. The metric classes themselves are RVM's, imported unchanged.

USAGE
    python reproduce_rvm_lr.py --data "D:/.../Test Dataset/videomatte_512x288"
        --pred D:/.../rvm_repro_512x288 --out D:/.../rvm_repro_512x288.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model import MattingNetwork  # noqa: E402
from inference import convert_video, auto_downsample_ratio  # noqa: E402
from evaluation import evaluate_lr as official  # noqa: E402  RVM's numpy metrics, unchanged
from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD  # noqa: E402  score()'s

from validate_spectrum import log, score  # noqa: E402

# RVM paper, Table 1, VideoMatte240K 512x288, row "Ours". Alpha x1e3, dtSSD x1e2.
PAPER = {"pha_mad": 6.08, "pha_mse": 1.47, "pha_grad": 0.88, "pha_conn": 0.41,
         "pha_dtssd": 1.36}
METRICS = list(PAPER) + ["fgr_mse"]
BAND = 0.05
XCHECK_TOL = 1e-3


def read(path: str, flag: int) -> np.ndarray:
    """Read an image exactly as `evaluate_lr.py` does: float32 in [0, 1]."""
    img = cv2.imread(path, flag)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32) / 255


def official_clip(true_clip: str, pred_clip: str, m: Dict) -> Dict[str, List[float]]:
    """`Evaluator.evaluate_worker` from evaluate_lr.py, line for line, minus tqdm/threads."""
    out = {k: [] for k in METRICS}
    pred_tm1 = true_tm1 = None
    for i, name in enumerate(sorted(os.listdir(os.path.join(pred_clip, "pha")))):
        true = read(os.path.join(true_clip, "pha", name), cv2.IMREAD_GRAYSCALE)
        pred = read(os.path.join(pred_clip, "pha", name), cv2.IMREAD_GRAYSCALE)
        out["pha_mad"].append(float(m["mad"](pred, true)))
        out["pha_mse"].append(float(m["mse"](pred, true)))
        out["pha_grad"].append(float(m["grad"](pred, true)))
        out["pha_conn"].append(float(m["conn"](pred, true)))
        out["pha_dtssd"].append(0.0 if i == 0 else
                                float(m["dtssd"](pred, pred_tm1, true, true_tm1)))
        pred_tm1, true_tm1 = pred, true
        true_fgr = read(os.path.join(true_clip, "fgr", name), cv2.IMREAD_COLOR)
        pred_fgr = read(os.path.join(pred_clip, "fgr", name), cv2.IMREAD_COLOR)
        mask = true > 0
        out["fgr_mse"].append(float(m["mse"](pred_fgr[mask], true_fgr[mask])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="extracted videomatte_512x288 (holds videomatte_motion/_static)")
    ap.add_argument("--pred", required=True,
                    help="prediction root; each clip's folder is deleted and rewritten")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--downsample-ratio", type=float, default=1.0,
                    help="1.0: the paper evaluates 512x288 without DGF")
    ap.add_argument("--seq-chunk", type=int, default=1)
    args = ap.parse_args()

    subsets = sorted(d for d in os.listdir(args.data)
                     if os.path.isdir(os.path.join(args.data, d)))
    clips = [(s, c) for s in subsets for c in sorted(os.listdir(os.path.join(args.data, s)))]
    first = os.path.join(args.data, *clips[0], "com")
    h, w = cv2.imread(os.path.join(first, sorted(os.listdir(first))[0])).shape[:2]
    if (h, w) != (288, 512) or auto_downsample_ratio(h, w) != args.downsample_ratio:
        raise RuntimeError(f"frames are {w}x{h}, auto ratio {auto_downsample_ratio(h, w)}, "
                           f"--downsample-ratio {args.downsample_ratio}: not the paper setting")
    with open(args.checkpoint, "rb") as fh:
        ckpt_sha = hashlib.sha256(fh.read()).hexdigest()
    log(f"[info] {len(clips)} clips in {subsets}; {w}x{h}; ratio {args.downsample_ratio}; "
        f"seq_chunk {args.seq_chunk}; fp32; {torch.cuda.get_device_name()}")

    model = MattingNetwork(args.variant).eval().cuda()
    model.load_state_dict(torch.load(args.checkpoint))
    t0 = time.time()
    for k, (subset, clip) in enumerate(clips):
        dst = os.path.join(args.pred, subset, clip)
        shutil.rmtree(dst, ignore_errors=True)
        with torch.no_grad():
            convert_video(model, input_source=os.path.join(args.data, subset, clip, "com"),
                          output_type="png_sequence", output_alpha=os.path.join(dst, "pha"),
                          output_foreground=os.path.join(dst, "fgr"),
                          downsample_ratio=args.downsample_ratio, seq_chunk=args.seq_chunk,
                          progress=False)
        truth = sorted(os.listdir(os.path.join(args.data, subset, clip, "pha")))
        for kind in ("pha", "fgr"):
            if sorted(os.listdir(os.path.join(dst, kind))) != truth:
                raise RuntimeError(f"{subset}/{clip}/{kind}: prediction names differ from truth")
        log(f"[infer] {k + 1}/{len(clips)} {subset}/{clip}  ({time.time() - t0:.0f}s)")

    m = {"mad": official.MetricMAD(), "mse": official.MetricMSE(),
         "grad": official.MetricGRAD(), "conn": official.MetricCONN(),
         "dtssd": official.MetricDTSSD()}
    ours_metrics = (MetricMAD(), MetricMSE(), MetricDTSSD())
    per_clip, worst = [], 0.0
    for k, (subset, clip) in enumerate(clips):
        true_clip = os.path.join(args.data, subset, clip)
        pred_clip = os.path.join(args.pred, subset, clip)
        off = official_clip(true_clip, pred_clip, m)
        ours = score(os.path.join(true_clip, "pha"), os.path.join(pred_clip, "pha"),
                     *ours_metrics, warmup=0)
        off_mad = float(np.mean(off["pha_mad"]))
        off_dt = float(np.mean(off["pha_dtssd"][1:]))  # score()'s convention: no frame 0
        diff = max(abs(ours["mad"] / off_mad - 1), abs(ours["dtssd"] / off_dt - 1))
        worst = max(worst, diff)
        per_clip.append({"subset": subset, "clip": clip, "frames": len(off["pha_mad"]),
                         **{k2: float(np.mean(v)) for k2, v in off.items()},
                         "ours_mad": ours["mad"], "ours_dtssd": ours["dtssd"],
                         "xcheck_rel_diff": diff, "_per_frame": off})
        log(f"[score] {k + 1}/{len(clips)} {subset}/{clip}  MAD {off_mad:.3f}  "
            f"ours {ours['mad']:.3f}  rel diff {diff:.1e}")

    def pooled(rows, key, skip_first=False):
        return float(np.mean([x for r in rows for x in r["_per_frame"][key][int(skip_first):]]))

    measured = {k: pooled(per_clip, k) for k in METRICS}
    dt_excl = pooled(per_clip, "pha_dtssd", skip_first=True)
    by_subset = {s: {k: pooled([r for r in per_clip if r["subset"] == s], k) for k in METRICS}
                 for s in subsets}
    rel = {k: measured[k] / PAPER[k] - 1 for k in PAPER}
    reproduced = abs(rel["pha_mad"]) <= BAND and abs(rel["pha_dtssd"]) <= BAND
    xcheck_ok = worst <= XCHECK_TOL

    log(f"\n=== stock RVM, VideoMatte240K 512x288, {len(clips)} clips ===")
    log(f"  {'metric':<10}{'paper':>8}{'measured':>10}{'diff':>9}")
    for k in METRICS:
        p = PAPER.get(k)
        log(f"  {k:<10}{(f'{p:.2f}' if p else '-'):>8}{measured[k]:>10.3f}"
            + (f"{rel[k]:>+8.1%}" if p else ""))
    log(f"  pha_dtssd excluding frame 0: {dt_excl:.3f}")
    for s in subsets:
        log(f"  {s}: MAD {by_subset[s]['pha_mad']:.3f}  dtSSD {by_subset[s]['pha_dtssd']:.3f}")
    log(f"\n  PAPER: {'REPRODUCED' if reproduced else 'NOT REPRODUCED'} (band +/-{BAND:.0%} "
        f"on MAD and dtSSD)")
    log(f"  METRIC CROSS-CHECK: {'PASS' if xcheck_ok else 'FAIL'} (worst clip rel diff "
        f"{worst:.1e}, tolerance {XCHECK_TOL:.0e})")

    for r in per_clip:
        r.pop("_per_frame")
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"checkpoint": {"path": os.path.abspath(args.checkpoint), "sha256": ckpt_sha},
                   "settings": {"downsample_ratio": args.downsample_ratio,
                                "seq_chunk": args.seq_chunk, "dtype": "float32",
                                "gpu": torch.cuda.get_device_name(),
                                "torch": torch.__version__},
                   "paper": PAPER, "measured": measured, "rel_diff_vs_paper": rel,
                   "pha_dtssd_excl_frame0": dt_excl,
                   "by_subset": by_subset, "reproduced": reproduced,
                   "xcheck_worst_rel_diff": worst, "xcheck_pass": xcheck_ok,
                   "per_clip": per_clip}, fh, indent=2)
    log(f"\n[ok] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
