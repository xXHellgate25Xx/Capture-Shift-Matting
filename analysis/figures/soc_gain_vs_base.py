"""Figure: online SOC gain (Task 1) against the base model's L4 error (Task 1 MAD x1e3).

Scatter, no connecting line: the three fitted bases differ in recipe and seed, so they are not a
curve. Error bars: 95% cluster-bootstrap CIs (foregrounds resampled, 4000 draws) of both the gain
and the base's L4 MAD, from soc_ci.json (written by paper1_analysis/s25_soc_ci.py).
Run: python soc_gain_vs_base.py  ->  ../soc_gain_vs_base.pdf
"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#222222", "#6b6b66", "#e6e5e0"
DATA = json.load(open(os.path.join(HERE, "soc_ci.json"), encoding="utf-8"))

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif"})
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.9), sharey=True)
for ax, (title, pts) in zip(axes, DATA.items()):
    for lab, e in pts.items():
        x, y = e["base_L4"], e["G"]
        xerr = [[x - e["base_L4_ci"][0]], [e["base_L4_ci"][1] - x]]
        yerr = [[y - e["G_ci"][0]], [e["G_ci"][1] - y]]
        stock = lab == "stock"
        color = ORANGE if stock else BLUE
        ax.errorbar([x], [y], xerr=xerr, yerr=yerr, fmt="none", ecolor=color, elinewidth=0.8,
                    capsize=2, alpha=0.7, zorder=2)
        if stock:
            ax.scatter([x], [y], s=36, facecolor="white", edgecolor=ORANGE, linewidth=1.6, zorder=3,
                       marker="s", label="stock (released, already SOC-adapted)")
        else:
            ax.scatter([x], [y], s=36, color=BLUE, edgecolor="white", linewidth=1.2, zorder=3,
                       label="fitted bases")
        ax.annotate(lab, (x, y), xytext=(5, -10) if lab == "fit-1" else (5, 3), textcoords="offset points", color=INK, fontsize=8)
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xlabel("Base MAD at L4, Task 1 ($\\times10^{3}$)")
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Online SOC gain $G$, Task 1 (points)")
axes[0].set_ylim(-5, 72)
h, l = axes[0].get_legend_handles_labels()
uniq = dict(zip(l, h))
fig.legend(list(uniq.values()), list(uniq.keys()), loc="lower center", ncol=2, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.09, 1, 1))
out = os.path.join(HERE, "..", "soc_gain_vs_base.pdf")
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print(out)
