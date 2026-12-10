"""PLAN S, S2.5 (follow-up): qualitative figure for the test-time updates under blur L4.

The two Tier-A subjects whose backgrounds are CC BY 2.0 (source clips 0096 and 0082), frame 50,
blur L4. For each subject two rows show the SAME predictions judged against the two ground
truths: Task 1 (blurred alpha b*alpha) and Task 2 (sharp alpha). Columns: input, that row's
truth, stock RVM MobileNetV3, RVM + GRU-TTT, MODNet fit-1, fit-1 + online SOC. Each prediction is
drawn in grey with its absolute error against the row's truth in magenta; the crop MAD (x1e3)
is printed in each cell.

Writes s25_qualitative_updates.png / .pdf and s25_qualitative_updates_summary.txt next to this
script (or --out). Run (laptop VM): python3 s25_qualitative_updates.py --root "$HOME/mnt/Dataset"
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
SOURCES, FRAME, CROP, LEVEL = ("0096", "0082"), 50, 128, 4
CREDIT = {"0082": 'TCB roomwall__0014, "Old Swan House" by HerewardL, CC BY 2.0',
          "0096": 'TCB Beach__0008, "Beach" by seanmacentee, CC BY 2.0'}
MODELS = [("RVM", "blur_pred_q_corr_stock"), ("RVM + GRU-TTT", "blur_pred_q_corr_arm2"),
          ("MODNet fit-1", "blur_pred_modnet2_ft0dec_stock"),
          ("fit-1 + SOC", "blur_pred_modnet2_ft0dec_soc_online")]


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
    g = np.repeat(pred[..., None], 3, -1) * 0.85
    e = np.clip(np.abs(pred - truth) / 0.5, 0, 1)[..., None]
    return (1 - e) * g + e * np.array([0.91, 0.12, 0.55])


def best_crop(alpha):
    band = ((alpha > 0.05) & (alpha < 0.95)).astype(np.float64)
    integ = cv2.integral(band)
    best, box = -1, (0, 0)
    for y in range(0, alpha.shape[0] - CROP + 1, 4):
        for x in range(0, alpha.shape[1] - CROP + 1, 4):
            n = integ[y + CROP, x + CROP] - integ[y, x + CROP] - integ[y + CROP, x] + integ[y, x]
            if n > best:
                best, box = n, (y, x)
    return box


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    sys.stdout = Tee(os.path.join(a.out, "s25_qualitative_updates_summary.txt"))
    cap = os.path.join(a.root, "tier_a_capture")
    with open(os.path.join(cap, "blur", "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    name = f"{FRAME:04d}.png"
    ncol = 2 + len(MODELS)
    fig, axes = plt.subplots(2 * len(SOURCES), ncol, figsize=(5.4, 3.72))
    for si, src in enumerate(SOURCES):
        clip = [c for c in man["clips"] if c["source_clip"] == src and c["level"] == LEVEL][0]
        alpha = gray(os.path.join(a.root, "tier_a_sd", "videomatte_static", src, "pha", name))
        truths = {"T1": hblur(alpha, clip["param"]), "T2": alpha}
        y0, x0 = best_crop(alpha)
        sl = (slice(y0, y0 + CROP), slice(x0, x0 + CROP))
        print(f"subject {src} ({CREDIT[src]}), clip {clip['clip']}, blur L{LEVEL} ({clip['param']} px),"
              f" frame {FRAME}, crop y {y0}:{y0 + CROP} x {x0}:{x0 + CROP}")
        frame = rgb(os.path.join(cap, "blur", man["subset"], clip["clip"], "com", name))
        preds = {m: gray(os.path.join(cap, d, man["subset"], clip["clip"], "pha", name)) for m, d in MODELS}
        for ti, task in enumerate(("T1", "T2")):
            r = 2 * si + ti
            truth = truths[task]
            cells = [frame[sl] if ti == 0 else None, np.repeat(truth[sl][..., None], 3, -1)]
            labels = ["", ""]
            for m, _ in MODELS:
                p = preds[m]
                cells.append(overlay(p[sl], truth[sl]))
                mad = float(np.abs(p[sl] - truth[sl]).mean() * 1e3)
                labels.append(f"{mad:.1f}")
                print(f"  {task} | {m}: crop MAD x1e3 {mad:.1f}")
            for c in range(ncol):
                ax = axes[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                if cells[c] is None:
                    ax.axis("off")
                    continue
                ax.imshow(cells[c], interpolation="nearest", vmin=0, vmax=1)
                for s in ax.spines.values():
                    s.set_linewidth(0.4)
                if labels[c]:
                    ax.text(0.97, 0.04, labels[c], transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=8, color="white",
                            bbox=dict(boxstyle="round,pad=0.15", fc="#222222", ec="none", alpha=0.75))
            axes[r, 1].set_ylabel({"T1": "Task 1", "T2": "Task 2"}[task], fontsize=8)
            if r == 0:
                for c, t in enumerate(["Input", "Truth", "RVM", "+ GRU-TTT", "MODNet fit-1", "+ SOC"]):
                    axes[r, c].set_title(t, fontsize=8)
    fig.tight_layout(pad=0.2, w_pad=0.15, h_pad=0.15)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"s25_qualitative_updates.{ext}"), dpi=300)
    print("wrote s25_qualitative_updates.png / .pdf")


if __name__ == "__main__":
    main()
