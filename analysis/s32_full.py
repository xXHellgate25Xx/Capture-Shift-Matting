"""PLAN S3.2 (tasks.md 2026-12-05): Part I on the full pool of 114 evaluation clips ("Pool A").

No inference. Reads run_s32.ps1's full_stock_<model>_<ladder>.json (+ _blurtruth for blur) and
the H files, runs s2_tables.part1 (same statistics: subject and cluster sign tests, Spearman rho,
95% cluster-bootstrap CI over foregrounds, 4000 draws, seed 0) and writes
    s32_results.json, s32_summary.txt
    latex_tables/part1.tex          Table 2: Pool A + H (blur, H.264)
    latex_tables/part1_stats.tex    sign tests + rho for every cell of Table 2
    latex_tables/part1_temporal.tex dtSSD / MSE L0->L4 changes for every cell of Table 2
    latex_tables/part1_abs.tex      absolute increases + the 4:2:0 extra (JPEG, Pool A)
next to this script (or --out). PARITY: the 24 Tier-A clips are a subset of Pool A built with
the same parameters and seed; every Pool-A file must reproduce the Tier-A file per clip.
Run (laptop VM): python3 s32_full.py --root "$HOME/mnt/Dataset"
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import s2_latex as sl
import s2_tables as s2

HERE = os.path.dirname(os.path.abspath(__file__))
TAG = {"RVM MobileNetV3": "rvm", "RVM ResNet-50": "rvmr50", "MODNet": "modnet",
       "VMFormer": "vmformer", "BGMv2, base": "bgmv2", "MatAnyone": "matanyone_t50"}
HTAG = {"RVM MobileNetV3": ("tier_h_q_corr_{c}.json", "arm:stock"),
        "RVM ResNet-50": ("tier_h_stock_rvmr50_{c}.json", "rows")}
CELLS = ["blur_T1", "blur_T2", "noise", "jpeg444", "jpeg420", "H_T1", "H_T2", "H264", "H264_420"]
ROW = {"blur_T1": "Blur, T1", "blur_T2": "Blur, T2", "noise": "Noise", "jpeg444": "JPEG 4:4:4",
       "jpeg420": "JPEG 4:2:0", "H_T1": "H blur, T1", "H_T2": "H blur, T2",
       "H264": "H H.264 4:4:4", "H264_420": "H H.264 4:2:0"}
TIER_A = {"blur_T1", "blur_T2", "noise", "jpeg444", "jpeg420"}


def spec(model):
    t = TAG[model]
    d = {"blur_T1": (f"full_stock_{t}_blur_blurtruth.json", "rb:stock"),
         "blur_T2": (f"full_stock_{t}_blur.json", "rows"),
         "noise": (f"full_stock_{t}_noise.json", "rows"),
         "jpeg444": (f"full_stock_{t}_jpeg.json", "rows"),
         "jpeg420": (f"full_stock_{t}_jpeg420.json", "rows"),
         "H_T1": s2.PART1[model]["H_T1"], "H_T2": s2.PART1[model]["H_T2"]}
    f, k = HTAG.get(model, (f"tier_h_stock_{t}_{{c}}.json", "rows"))
    d["H264"], d["H264_420"] = (f.format(c="h264"), k), (f.format(c="h264_420"), k)
    return d


def parity(root, log):
    """Pool A vs the Tier-A files of s2_tables.PART1, per (source clip, level)."""
    worst, n = 0.0, 0
    for m in TAG:
        for cell in sorted(TIER_A):
            fn, key = s2.PART1[m][cell]
            old = s2.rows_of(s2.load(os.path.join(root, fn)), key)
            fnn, keyn = spec(m)[cell]
            new = s2.rows_of(s2.load(os.path.join(root, fnn)), keyn)
            o = {(r.get("pair_key") or r["clip"], int(r["level"])): r["mad"] for r in old}
            nw = {(r.get("pair_key") or r["clip"], int(r["level"])): r["mad"] for r in new}
            miss = [k for k in o if k not in nw]
            rel = max(abs(nw[k] - o[k]) / o[k] for k in o if k in nw)
            worst, n = max(worst, rel), n + 1
            if miss or rel > 1e-6:
                log(f"  PARITY FAIL {m} {cell}: missing {len(miss)}, max rel {rel:.2e}")
    log(f"  parity: {n} model-cells, Tier-A clips all found, max rel diff {worst:.2e}")
    return worst


def head():
    return sl.model_head()


def t_part1(p1):
    rows = ["Clean MAD, Pool A & " + " & ".join(f"{p1[m]['blur_T2']['mad'][0]:.2f}" for m in TAG) + " \\\\",
            "Clean MAD, H & " + " & ".join(f"{p1[m]['H_T2']['mad'][0]:.2f}" for m in TAG) + " \\\\",
            "\\midrule"]
    for c in CELLS:
        if c == "H_T1":
            rows.append("\\midrule")
        cells = []
        for m in TAG:
            x = p1[m][c]
            lo, hi = x["increase_pct_ci95"]
            cells.append(f"\\ci{{{sl.sgn(x['increase_pct'])}\\%}}{{{sl.num(lo)}}}{{{sl.num(hi)}}}")
        rows.append(f"{ROW[c]} & " + " & ".join(cells) + " \\\\")
    cap = ("Robustness of six models: RVM~\\cite{lin2022rvm} with MobileNetV3 and ResNet-50 "
           "backbones, MODNet~\\cite{ke2022modnet}, VMFormer~\\cite{li2024vmformer}, "
           "BGMv2~\\cite{lin2021bgmv2} (base network) and MatAnyone~\\cite{yang2025matanyone}, "
           "on Pool~A (114 clips, 24 foregrounds) and on the held-out set H (24 clips, one "
           "foreground each). Clean error is MAD ($\\times10^{3}$) at L0; the other rows give the "
           "relative increase in mean MAD from L0 to L4, with a 95\\% cluster-bootstrap "
           "confidence interval below it (foregrounds resampled, 4,000 draws). T1: "
           "image-consistent matting (blurred alpha); T2: scene-alpha recovery (sharp alpha). "
           "Sign tests and Spearman's $\\rho$ are in Table~\\ref{tab:part1stats}, absolute "
           "increases in Table~\\ref{tab:part1abs}; the 24-clip \\tierA{} values are in "
           "Table~\\ref{tab:part1tierA}. MatAnyone receives an exact first-frame mask and BGMv2 "
           "an aligned background plate.")
    return sl.table("tab:part1", cap, "@{}lcccccc@{}", head(), rows)


def t_stats(p1):
    rows = []
    for c in CELLS:
        cells = []
        for m in TAG:
            st, rho = p1[m][c]["sign_test"], p1[m][c]["spearman_rho"]
            top = f"{st['increases']}/{st['n']}"
            if c in TIER_A:
                top += f", {st['cluster_increases']}/{st['clusters']}"
            cells.append(f"\\twoline{{{top}}}{{$\\rho$ {sl.num(rho, 2)}}}")
        rows.append(f"{ROW[c]} & " + " & ".join(cells) + " \\\\")
    cap = ("Statistics behind Table~\\ref{tab:part1}. First line: subjects whose MAD is higher "
           "at L4 than at L0, of all subjects without a tie, and on Pool~A the same count for "
           "the 24 foreground clusters (each the mean of its subjects' differences); on H every "
           "subject has its own foreground. Second line: Spearman's $\\rho$ between level and MAD "
           "over all subject--level pairs. With 114 subjects, 66 increases give a one-sided "
           "$p < 0.05$; with 24 subjects or clusters, 17 are needed.")
    return sl.table("tab:part1stats", cap, "@{}lcccccc@{}", head(), rows)


def t_temporal(p1):
    hd = ["& & \\multicolumn{5}{c}{Pool A} & \\multicolumn{4}{c}{H} \\\\",
          "\\cmidrule(lr){3-7}\\cmidrule(l){8-11}",
          "& & \\multicolumn{2}{c}{Blur} & Noise & \\multicolumn{2}{c}{JPEG} & "
          "\\multicolumn{2}{c}{Blur} & \\multicolumn{2}{c}{H.264} \\\\",
          "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(l){10-11}",
          "Metric & Model & T1 & T2 & & 4:4:4 & 4:2:0 & T1 & T2 & 4:4:4 & 4:2:0 \\\\"]
    rows = []
    for metric, key in (("dtSSD", "dtssd_increase_pct"), ("MSE", "mse_increase_pct")):
        for i, m in enumerate(TAG):
            first = f"\\multirow{{6}}{{*}}{{{metric}}}" if i == 0 else ""
            rows.append(f"{first} & {m} & " + " & ".join(sl.sgn(p1[m][c][key]) for c in CELLS) + " \\\\")
        if metric == "dtSSD":
            rows.append("\\midrule")
    cap = ("Relative change (\\%) from L0 to L4 of the mean temporal error dtSSD and of the mean "
           "MSE, for the ladders of Table~\\ref{tab:part1}. A negative dtSSD change means that the "
           "mattes flicker less at L4 than on clean input.")
    return sl.table("tab:part1temporal", cap, "@{}llrrrrrrrrr@{}", hd, rows)


def t_abs(p1):
    hd = ["& \\multicolumn{5}{c}{Pool A} & \\multicolumn{4}{c}{H} & 4:2:0 extra \\\\",
          "\\cmidrule(lr){2-6}\\cmidrule(lr){7-10}",
          "& \\multicolumn{2}{c}{Blur} & Noise & \\multicolumn{2}{c}{JPEG} & "
          "\\multicolumn{2}{c}{Blur} & \\multicolumn{2}{c}{H.264} & JPEG, Pool A \\\\",
          "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}",
          "Model & T1 & T2 & & 4:4:4 & 4:2:0 & T1 & T2 & 4:4:4 & 4:2:0 & (ratio) \\\\"]
    rows = []
    for m in TAG:
        x = {c: p1[m][c]["increase_abs"] for c in CELLS}
        extra = x["jpeg420"] - x["jpeg444"]
        ratio = x["jpeg420"] / x["jpeg444"] if x["jpeg444"] > 0 else float("nan")
        rows.append(f"{m} & " + " & ".join(sl.sgn(x[c], 2) for c in CELLS)
                    + f" & {sl.sgn(extra, 2)} ({ratio:.1f}$\\times$) \\\\")
    cap = ("Absolute increase in mean MAD ($\\times10^{3}$) from L0 to L4, the companion of "
           "Table~\\ref{tab:part1}. The last column is the extra increase caused by 4:2:0 "
           "subsampling at the same JPEG qualities on Pool~A, and the ratio of the 4:2:0 to "
           "the 4:4:4 increase.")
    return sl.table("tab:part1abs", cap, "@{}lcccccccccc@{}", hd, rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    sys.stdout = s2.Tee(os.path.join(a.out, "s32_summary.txt"))
    log = print
    log("s32_full.py: Part I on Pool A (114 clips) + H")
    worst = parity(a.root, log)
    s2.PART1 = {m: spec(m) for m in TAG}
    p1 = s2.part1(a.root, np.random.default_rng(0))
    for m in TAG:
        log(f"\n{m}")
        for c in CELLS:
            e = p1[m][c]
            if "missing" in e:
                log(f"  {ROW[c]:14s} MISSING {e['missing']}")
                continue
            st = e["sign_test"]
            log(f"  {ROW[c]:14s} n {e['subjects']:3d} fg {e['foregrounds']:2d}  MAD " + " ".join(f"{v:6.2f}" for v in e["mad"])
                + f"  {e['increase_pct']:+6.1f}% {e['increase_pct_ci95']}  abs {e['increase_abs']:+.2f}"
                f"  {st['increases']}/{st['n']} p {st['p']:.4f}, cl {st['cluster_increases']}/{st['clusters']}"
                f" p {st['cluster_p']:.4f}, rho {e['spearman_rho']:+.2f}, dtSSD {e.get('dtssd_increase_pct', 0):+.1f}%")
        r = p1[m]["jpeg420"]["increase_abs"] / p1[m]["jpeg444"]["increase_abs"]
        log(f"  JPEG 4:2:0 / 4:4:4 increase ratio {r:.2f}")
    out_t = os.path.join(a.out, "latex_tables")
    os.makedirs(out_t, exist_ok=True)
    for fn, f in (("part1.tex", t_part1), ("part1_stats.tex", t_stats),
                  ("part1_temporal.tex", t_temporal), ("part1_abs.tex", t_abs)):
        with open(os.path.join(out_t, fn), "w", encoding="utf-8") as fh:
            fh.write(f(p1))
        log(f"wrote latex_tables/{fn}")
    with open(os.path.join(a.out, "s32_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"part1": p1, "parity_max_rel": worst}, fh, indent=1)
    log("wrote s32_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
