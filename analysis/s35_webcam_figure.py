"""PLAN S3.3b (tasks.md 2026-12-10): qualitative figure from the author's three webcam clips.

No ground truth exists; the figure shows each model's alpha (white = foreground) on four frames:
a sharp frame with both hands raised (normal light), a frame with fast-waving, motion-blurred hands (normal light; clip 2 frame 95, the strongest frame-to-frame change of the clip), and two
low-light frames (blurred hands; dark shirt against a dark wall). Columns: input, RVM MobileNetV3,
RVM + GRU-TTT, MODNet fit-1 ("fit-1"), fit-1 + online SOC, VMFormer, BGMv2 (plate = median of the empty frames
just after the person leaves; webcam_prepare.py). The summary also gives, per clip, the mean absolute
change each update makes to its base's alpha (x1e3, all frames after the 10-frame warm-up).

Writes s35_webcam.pdf / .png and s35_webcam_summary.txt next to this script (or --out).
Run (laptop VM): python3 s35_webcam_figure.py --root "$HOME/mnt/Dataset"
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif"})

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = "videomatte_static"
CLIPS = {"0000": ("normal light", 29.63), "0001": ("motion", 29.64), "0002": ("low light", 14.90)}
FRAMES = [("0000", 223), ("0001", 95), ("0002", 56), ("0002", 138)]
MODELS = [("RVM", "webcam_spectrum_pred_q_corr_stock"), ("+ GRU-TTT", "webcam_spectrum_pred_q_corr_arm2"),
          ("fit-1", "webcam_spectrum_pred_modnet2_ft0dec_stock"),
          ("+ SOC", "webcam_spectrum_pred_modnet2_ft0dec_soc_online"),
          ("VMFormer", "webcam_spectrum_pred_vmformer"), ("BGMv2", "webcam_spectrum_pred_bgmv2")]
PAIRS = [("GRU-TTT vs RVM", 1, 0), ("SOC vs fit-1", 3, 2)]


class Tee:
    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def alpha(root, d, clip, i):
    return np.asarray(Image.open(os.path.join(root, d, SUB, clip, "pha", f"{i:04d}.png")).convert("L"),
                      np.float32) / 255.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    sys.stdout = Tee(os.path.join(a.out, "s35_webcam_summary.txt"))
    print("s35_webcam_figure.py: qualitative webcam figure (no ground truth)")
    for clip, (name, fps) in CLIPS.items():
        n = len(os.listdir(os.path.join(a.root, MODELS[0][1], SUB, clip, "pha")))
        for lab, u, b in PAIRS:
            diffs = [np.abs(alpha(a.root, MODELS[u][1], clip, i) - alpha(a.root, MODELS[b][1], clip, i)).mean()
                     for i in range(10, n)]
            print(f"  clip {clip} ({name}, {n} frames): {lab}: mean |delta alpha| x1e3 {1e3 * np.mean(diffs):.2f}"
                  f" (max frame {1e3 * np.max(diffs):.2f})")
    fig, axes = plt.subplots(len(FRAMES), 1 + len(MODELS), figsize=(5.4, 2.15))
    for r, (clip, i) in enumerate(FRAMES):
        name, fps = CLIPS[clip]
        print(f"  row {r + 1}: clip {clip} ({name}), frame {i} (t = {i / fps:.2f} s)")
        img = Image.open(os.path.join(a.root, "webcam_spectrum", SUB, clip, "com", f"{i:04d}.png"))
        cells = [np.asarray(img)] + [alpha(a.root, d, clip, i) for _, d in MODELS]
        for c, cell in enumerate(cells):
            ax = axes[r, c]
            ax.imshow(cell, cmap="gray" if c else None, vmin=0, vmax=1, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if r == 0:
                ax.set_title((["Input"] + [m for m, _ in MODELS])[c], fontsize=8)
        axes[r, 0].set_ylabel(["Normal", "Motion", "Low\nlight", "Low\nlight"][r], fontsize=8)
    fig.tight_layout(pad=0.15, w_pad=0.1, h_pad=0.1)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.out, f"s35_webcam.{ext}"), dpi=300)
    print("wrote s35_webcam.png / .pdf")


if __name__ == "__main__":
    main()
