"""PLAN S, S2.5(i): qualitative figure from existing predictions (no inference).

One of the two Tier-A subjects whose background is CC BY 2.0 (source clips 0082 and 0096; see
CREDIT), frame 50, the 128-px crop with the most semi-transparent pixels (hair). Rows: clean (L0), blur L4, noise L4, JPEG 4:2:0 L4.
Columns: input, ground truth (blur row: the blurred alpha, Task 1), then RVM MobileNetV3,
VMFormer, MODNet and MatAnyone. Each prediction is shown in grey with its absolute error against
that row's truth overlaid in magenta.

Writes s25_qualitative.png / .pdf and s25_qualitative_summary.txt (crop box, per-cell MAD of the
crop) next to this script (or --out).
Run (laptop VM): python3 s25_qualitative.py --root "$HOME/mnt/Dataset"
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif"})

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES, FRAME, CROP = ("0082", "0096"), 50, 128
CREDIT = {"0082": 'TCB roomwall__0014, "Old Swan House" by HerewardL, CC BY 2.0',
          "0096": 'TCB Beach__0008, "Beach" by seanmacentee, CC BY 2.0'}
ROWS = [("Clean (L0)", "blur", 0), ("Blur L4 (T1)", "blur", 4), ("Noise L4", "noise", 4),
        ("JPEG 4:2:0 L4", "jpeg420", 4)]
MODELS = [("RVM", {"blur": "blur_pred_q_corr_stock", "noise": "noise_pred_stock",
                   "jpeg420": "jpeg420_pred_rvm"}),
          ("VMFormer", {"blur": "blur_pred_vmformer", "noise": "noise_pred_vmformer",
                        "jpeg420": "jpeg420_pred_vmformer"}),
          ("MODNet", {"blur": "blur_pred_modnet", "noise": "noise_pred_modnet",
                      "jpeg420": "jpeg420_pred_modnet"}),
          ("MatAnyone", {"blur": "blur_pred_matanyone_t50", "noise": "noise_pred_matanyone_t50",
                         "jpeg420": "jpeg420_pred_matanyone_t50"})]


class Tee:
    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def blur_kernel(length):
    half = length / 2.0
    reach = int(np.ceil(half - 0.5))
    taps = np.arange(-reach, reach + 1, dtype=np.float64)
    w = np.clip(np.minimum(taps + 0.5, half) - np.maximum(taps - 0.5, -half), 0.0, None)
    return w / w.sum()


def hblur(a, length):
    if length is None or length <= 1.0:
        return a
    w = blur_kernel(float(length))
    r = len(w) // 2
    p = np.pad(a, ((0, 0), (r, r)), mode="edge")
    return sum(wt * p[:, i:i + a.shape[1]] for i, wt in enumerate(w) if wt)


def gray(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    return im.astype(np.float64) / 255.0


def rgb(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def overlay(pred, truth):
    """Prediction in grey, absolute error in magenta (full magenta at error 0.5 or more)."""
    g = np.repeat(pred[..., None], 3, -1) * 0.85
    e = np.clip(np.abs(pred - truth) / 0.5, 0, 1)[..., None]
    mag = np.array([0.91, 0.12, 0.55])
    return (1 - e) * g + e * mag


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    sys.stdout = Tee(os.path.join(a.out, "s25_qualitative_summary.txt"))
    cap = os.path.join(a.root, "tier_a_capture")
    name = f"{FRAME:04d}.png"
    best = (-1, None, None, None)
    for src in SOURCES:          # the subject and crop with the most semi-transparent pixels
        al = gray(os.path.join(a.root, "tier_a_sd", "videomatte_static", src, "pha", name))
        band = ((al > 0.05) & (al < 0.95)).astype(np.float64)
        integ = cv2.integral(band)
        for y in range(0, al.shape[0] - CROP + 1, 4):
            for x in range(0, al.shape[1] - CROP + 1, 4):
                n = integ[y + CROP, x + CROP] - integ[y, x + CROP] - integ[y + CROP, x] + integ[y, x]
                if n > best[0]:
                    best = (n, src, (y, x), al)
    n, SOURCE, (y0, x0), alpha = best
    sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
    print(f"subject {SOURCE} ({CREDIT[SOURCE]}), frame {FRAME}, crop y {y0}:{y0 + CROP}"
          f" x {x0}:{x0 + CROP} ({int(n)} pixels with 0.05 < alpha < 0.95)")
    fig, axes = plt.subplots(len(ROWS), 2 + len(MODELS), figsize=(5.4, 3.75))
    cells = {}
    for r, (label, cond, level) in enumerate(ROWS):
        with open(os.path.join(cap, cond, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        clip = [c for c in man["clips"] if c["source_clip"] == SOURCE and c["level"] == level][0]
        truth = hblur(alpha, clip["param"]) if (cond == "blur" and level > 0) else alpha
        frame = rgb(os.path.join(cap, cond, man["subset"], clip["clip"], "com", name))
        row = [frame[sl], np.repeat(truth[sl][..., None], 3, -1)]
        for mname, dirs in MODELS:
            pred = gray(os.path.join(cap, dirs[cond], man["subset"], clip["clip"], "pha", name))
            row.append(overlay(pred[sl], truth[sl]))
            cells[f"{label} | {mname}"] = round(float(np.abs(pred[sl] - truth[sl]).mean() * 1e3), 1)
        for c, im in enumerate(row):
            ax = axes[r, c]
            ax.imshow(im, interpolation="nearest", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
            if r == 0:
                ax.set_title(["Input", "Truth"][c] if c < 2 else MODELS[c - 2][0], fontsize=8)
    fig.tight_layout(pad=0.2, w_pad=0.15, h_pad=0.15)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"s25_qualitative.{ext}"), dpi=300)
    print("crop MAD x1e3 per cell (against that row's truth):")
    for k, v in cells.items():
        print(f"  {k}: {v}")
    print("wrote s25_qualitative.png / .pdf")


if __name__ == "__main__":
    main()
