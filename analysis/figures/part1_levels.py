"""Figure: relative change of mean MAD and dtSSD from L0, per level, six models, five ladders.

Data: s2_results.json (paper1_analysis/s2_tables.py), part1 -> model -> ladder -> mad / dtssd
per level L0..L4. Run: python part1_levels.py path/to/s2_results.json -> ../part1_levels.pdf
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("RVM MobileNetV3", "RVM MNv3", "#2a78d6", "o"), ("RVM ResNet-50", "RVM R50", "#eb6834", "s"),
          ("MODNet", "MODNet", "#1baf7a", "^"), ("VMFormer", "VMFormer", "#eda100", "D"),
          ("BGMv2, base", "BGMv2", "#e87ba4", "v"), ("MatAnyone", "MatAnyone", "#008300", "P")]
LADDERS = [("blur_T1", "Blur, T1"), ("blur_T2", "Blur, T2"), ("noise", "Noise"),
           ("jpeg444", "JPEG 4:4:4"), ("jpeg420", "JPEG 4:2:0")]
INK, MUTED, GRID = "#222222", "#6b6b66", "#e6e5e0"

p1 = json.load(open(sys.argv[1], encoding="utf-8"))["part1"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK})
fig, axes = plt.subplots(2, 5, figsize=(5.4, 3.8), sharex=True)
for col, (lad, title) in enumerate(LADDERS):
    for row, (metric, label) in enumerate((("mad", "MAD"), ("dtssd", "dtSSD"))):
        ax = axes[row, col]
        for key, short, color, mk in MODELS:
            v = p1[key][lad][metric]
            rel = [100 * (x / v[0] - 1) for x in v]
            ax.plot(range(5), rel, color=color, lw=1.2, marker=mk, ms=3.2, label=short)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_yscale("symlog", linthresh=50)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xticks(range(5), ["L0", "", "L2", "", "L4"])
        if row == 0:
            ax.set_title(title, fontsize=8, color=INK)
        if col == 0:
            ax.set_ylabel(f"{label} change (%)")
        else:
            ax.set_yticklabels([])
ylims = [(-30, 300), (-30, 300)]
for row in range(2):
    for ax in axes[row]:
        ax.set_ylim(*ylims[row])
        ax.set_yticks([-25, 0, 25, 50, 100, 200])
    axes[row, 0].set_yticklabels(["$-$25", "0", "25", "50", "100", "200"])
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=1.6,
           columnspacing=1.2)
fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.3, h_pad=0.6)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "part1_levels.pdf")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print(out)
