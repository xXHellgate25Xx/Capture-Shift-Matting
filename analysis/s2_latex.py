"""PLAN S, S2.1-S2.3: LaTeX tables for the Paper-1 revision, from s2_results.json.

No new statistics: every number comes from s2_results.json, written by s2_tables.py.
Writes into --out (default: ./latex_tables next to this script)
    part1.tex           Table 2 with 95% cluster-bootstrap CIs under each relative increase
    part1_temporal.tex  relative L0->L4 increase of dtSSD and MSE (Part I)
    part1_stats.tex     sign tests (subjects, clusters) and Spearman rho for every Part-I cell
    perlevel.tex        G per level, L0..L4, for every update, Tier A (T1, T2)
    perlevel_h.tex      the same on H
    part2_metrics.tex   G on MAD, dtSSD and MSE for every update
    sensitivity.tex     every reading that changes with the margin (0.5 / 1 / 2) or the basis (g-bar / G)
    s2_latex_summary.txt  what was written, and every cell that needs a caption note
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [("RVM MobileNetV3", "RVM MobileNetV3"), ("RVM ResNet-50", "RVM ResNet-50"),
          ("MODNet", "MODNet"), ("VMFormer", "VMFormer"), ("BGMv2, base", "BGMv2, base"),
          ("MatAnyone", "MatAnyone")]
CELLS = ["blur_T1", "blur_T2", "noise", "jpeg444", "jpeg420", "H_T1", "H_T2"]
UPDATES = [("GRU-TTT, stock MNv3", "GRU-TTT (stock MNv3)"),
           ("GRU-TTT seed 1", "GRU-TTT, seed 1"),
           ("GRU-TTT seed 2", "GRU-TTT, seed 2"),
           ("GRU-TTT, stock R50", "GRU-TTT (stock R50)"),
           ("GRU-TTT, fitted RVM", "GRU-TTT (fitted RVM)"),
           ("Pixel-TTT, stock MNv3", "Pixel-TTT (stock MNv3)"),
           ("Pixel-TTT, fitted RVM", "Pixel-TTT (fitted RVM)"),
           ("Joint GRU-TTT", "Joint GRU-TTT"),
           ("Online SOC, stock", "SOC (stock MODNet)"),
           ("Online SOC, fit-1", "SOC (fit-1)"),
           ("Online SOC, fit-2", "SOC (fit-2)"),
           ("Online SOC, fit-3", "SOC (fit-3)")]
MARGINS = ("0.5", "1.0", "2.0")


class Tee:
    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def sgn(x: float, nd: int = 1) -> str:
    s = f"{x:+.{nd}f}"
    return s.replace("-", "$-$")


def num(x, nd: int = 1) -> str:
    if x is None:
        return "--"
    s = f"{x:.{nd}f}"
    if s in ("-0.0", "-0.00"):
        s = s[1:]
    return s.replace("-", "$-$")


def table(label, caption, colspec, head, rows, star=True, note=None):
    env = "table*" if star else "table"
    out = [f"\\begin{{{env}}}[!htbp]", "  \\centering", f"  \\caption{{{caption}}}",
           f"  \\label{{{label}}}", "  \\footnotesize", "  \\setlength{\\tabcolsep}{3.5pt}",
           "  \\begin{adjustbox}{max width=\\linewidth}", f"  \\begin{{tabular}}{{{colspec}}}",
           "    \\toprule"]
    out += ["    " + h for h in head]
    out.append("    \\midrule")
    out += ["    " + r for r in rows]
    out += ["    \\bottomrule", "  \\end{tabular}", "  \\end{adjustbox}"]
    if note:
        out.append(f"  \\par\\smallskip\\parbox{{\\linewidth}}{{\\scriptsize {note}}}")
    out.append(f"\\end{{{env}}}")
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- Part I
SHORT = {"RVM MobileNetV3": "RVM MNv3", "RVM ResNet-50": "RVM R50", "MODNet": "MODNet",
         "VMFormer": "VMFormer", "BGMv2, base": "BGMv2", "MatAnyone": "MatAnyone"}
ROWNAME = {"blur_T1": "Blur, T1", "blur_T2": "Blur, T2", "noise": "Noise",
           "jpeg444": "JPEG 4:4:4", "jpeg420": "JPEG 4:2:0", "H_T1": "H blur, T1",
           "H_T2": "H blur, T2"}


def model_head():
    return ["& " + " & ".join(SHORT[k] for k, _ in MODELS) + " \\\\"]


def part1(p1, log):
    rows, low_k, weak_cl, ns = [], [], [], set()
    rows.append("Clean MAD, \\tierA{} & " + " & ".join(
        f"{p1[k]['blur_T2']['mad'][0]:.2f}" for k, _ in MODELS) + " \\\\")
    rows.append("Clean MAD, H & " + " & ".join(
        f"{p1[k]['H_T2']['mad'][0]:.2f}" for k, _ in MODELS) + " \\\\")
    rows.append("\\midrule")
    for c in CELLS:
        cells = []
        for k, name in MODELS:
            x = p1[k][c]
            lo, hi = x["increase_pct_ci95"]
            cells.append(f"\\ci{{{sgn(x['increase_pct'])}\\%}}{{{num(lo)}}}{{{num(hi)}}}")
            st = x["sign_test"]
            ns.add(st["n"])
            if st["p"] >= 0.05:
                low_k.append(f"{name} {c}: {st['increases']}/{st['n']} p={st['p']:.4f}")
            if st["cluster_p"] >= 0.05:
                weak_cl.append(f"{name} {c}: clusters {st['cluster_increases']}/{st['clusters']}"
                               f" p={st['cluster_p']:.4f}")
        rows.append(f"{ROWNAME[c]} & " + " & ".join(cells) + " \\\\")
    log(f"  Part I: subject n values seen {sorted(ns)}")
    log("  Part I cells with subject p >= 0.05: " + (", ".join(low_k) or "none"))
    log("  Part I cells with cluster p >= 0.05: " + (", ".join(weak_cl) or "none"))
    mink = min(p1[k][c]["sign_test"]["increases"] for k, _ in MODELS for c in CELLS)
    maxp = max(p1[k][c]["sign_test"]["p"] for k, _ in MODELS for c in CELLS)
    log(f"  Part I: min subjects with an increase {mink}; max subject p {maxp:.4f}")
    cap = ("Robustness of six models: RVM~\\cite{lin2022rvm} with MobileNetV3 and ResNet-50 "
           "backbones, MODNet~\\cite{ke2022modnet}, VMFormer~\\cite{li2024vmformer}, "
           "BGMv2~\\cite{lin2021bgmv2} (base network) and MatAnyone~\\cite{yang2025matanyone}. "
           "Clean error is MAD ($\\times10^{3}$) at L0; the other rows give the relative increase "
           "in mean MAD from L0 to L4, with a 95\\% cluster-bootstrap confidence interval below it "
           "(foregrounds resampled, 4,000 draws). T1: image-consistent matting (blurred alpha); "
           "T2: scene-alpha recovery (sharp alpha). Sign tests and Spearman's $\\rho$ are in "
           "Table~\\ref{tab:part1stats}, absolute increases in Table~\\ref{tab:part1abs}. "
           "MatAnyone receives an exact first-frame mask and BGMv2 an aligned background plate.")
    return table("tab:part1", cap, "@{}lcccccc@{}", model_head(), rows)


def part1_temporal(p1, log):
    head = ["& & \\multicolumn{2}{c}{Blur} & Noise & \\multicolumn{2}{c}{JPEG} "
            "& \\multicolumn{2}{c}{H blur} \\\\",
            "\\cmidrule(lr){3-4}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
            "Metric & Model & T1 & T2 & & 4:4:4 & 4:2:0 & T1 & T2 \\\\"]
    rows = []
    for metric, key, label in (("dtSSD", "dtssd_increase_pct", "dtSSD"),
                               ("MSE", "mse_increase_pct", "MSE")):
        for i, (k, name) in enumerate(MODELS):
            first = f"\\multirow{{6}}{{*}}{{{label}}}" if i == 0 else ""
            cells = [sgn(p1[k][c][key]) for c in CELLS]
            rows.append(f"{first} & {name} & " + " & ".join(cells) + " \\\\")
        if metric == "dtSSD":
            rows.append("\\midrule")
    neg = [f"{n} {c} {p1[k][c]['dtssd_increase_pct']:+.1f}" for k, n in MODELS for c in CELLS
           if p1[k][c]["dtssd_increase_pct"] < 0]
    log("  Part I dtSSD decreases: " + (", ".join(neg) or "none"))
    cap = ("Relative change (\\%) from L0 to L4 of the mean temporal error dtSSD and of the mean "
           "MSE, for the ladders of Table~\\ref{tab:part1}. A negative dtSSD change means that the "
           "mattes flicker less at L4 than on clean input.")
    return table("tab:part1temporal", cap, "@{}llrrrrrrr@{}", head, rows)


def part1_stats(p1, log):
    rows = []
    for c in CELLS:
        cells = []
        for k, name in MODELS:
            st, rho = p1[k][c]["sign_test"], p1[k][c]["spearman_rho"]
            top = f"{st['increases']}/{st['n']}"
            if not c.startswith("H"):
                top += f", {st['cluster_increases']}/{st['clusters']}"
            cells.append(f"\\twoline{{{top}}}{{$\\rho$ {num(rho, 2)}}}")
        rows.append(f"{ROWNAME[c]} & " + " & ".join(cells) + " \\\\")
    cap = ("Statistics behind Table~\\ref{tab:part1}. First line: subjects whose MAD is higher "
           "at L4 than at L0, of all subjects without a tie, and on \\tierA{} the same count "
           "for the 10 foreground clusters (each the mean of its subjects' differences); on H "
           "every subject has its own foreground. Second line: Spearman's $\\rho$ between level "
           "and MAD over all subject--level pairs. With 24 subjects, 17 increases give a "
           "one-sided $p < 0.05$; with 10 clusters, 9 are needed. One MatAnyone subject on H "
           "(T2) has the same error at L0 and L4 and is dropped as a tie.")
    return table("tab:part1stats", cap, "@{}lcccccc@{}", model_head(), rows)


# ----------------------------------------------------------------------------- Part II
def perlevel(p2, log, ladder="A"):
    lname = "\\tierA{}" if ladder == "A" else "H"
    head = [f"& \\multicolumn{{5}}{{c}}{{{lname}, T1}} & \\multicolumn{{5}}{{c}}{{{lname}, T2}} \\\\",
            "\\cmidrule(lr){2-6}\\cmidrule(l){7-11}",
            "Update (base) " + "& L0 & L1 & L2 & L3 & L4 " * 2 + "\\\\"]
    rows = []
    for k, name in UPDATES:
        e, cells = p2[k], []
        for key in (f"{ladder}/T1", f"{ladder}/T2"):
            x = e.get(key)
            if not x or "G_per_level" not in x:
                cells += ["--"] * 5
            else:
                cells += [num(x["G_per_level"][str(L)]) for L in range(5)]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    if ladder == "A":
        cap = ("Gain of the mean at each level, $100\\,(1 - \\overline{\\mathrm{MAD}}_{\\text{update}}"
               " / \\overline{\\mathrm{MAD}}_{\\text{base}})$, in points, on the \\tierA{} blur "
               "ladder; $G$ in Tables~\\ref{tab:rvm} and~\\ref{tab:modnet} is the mean of each "
               "group of five. L0 is the clean clip, so its column is the gain without any capture "
               "shift. The two tasks share their L0 column. --: not run.")
        return table("tab:perlevel", cap, "@{}l" + "r" * 10 + "@{}", head, rows)
    cap = ("As Table~\\ref{tab:perlevel}, on the held-out H blur ladder. --: not run.")
    return table("tab:perlevelH", cap, "@{}l" + "r" * 10 + "@{}", head, rows)


def part2_metrics(p2, log):
    head = ["& \\multicolumn{3}{c}{\\tierA{}, T1} & \\multicolumn{3}{c}{\\tierA{}, T2} "
            "& \\multicolumn{3}{c}{H, T1} & \\multicolumn{3}{c}{H, T2} \\\\",
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}",
            "Update (base) " + "& MAD & dtSSD & MSE " * 4 + "\\\\"]
    rows = []
    for k, name in UPDATES:
        e, cells = p2[k], []
        for key in ("A/T1", "A/T2", "H/T1", "H/T2"):
            x = e.get(key)
            if not x or "G" not in x:
                cells += ["--"] * 3
            else:
                cells += [num(x["G"]), num(x.get("G_dtssd")), num(x.get("G_mse"))]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    cap = ("Gain of the mean $G$ (points, averaged over L0--L4) on three metrics: MAD as in the "
           "main tables, the temporal error dtSSD, and MSE. A positive dtSSD gain means less "
           "flicker than the base. --: not run.")
    return table("tab:part2metrics", cap, "@{}l" + "r" * 12 + "@{}", head, rows)


def good_on(e, margin, basis):
    """GOOD on both blur ladders for one task, on a given basis; None if a ladder is missing."""
    out = {}
    for task in ("T1", "T2"):
        xs = [e.get(f"{lad}/{task}") for lad in ("A", "H")]
        if any(x is None or "isolated" not in x for x in xs):
            out[task] = None
            continue
        out[task] = all(x["shift_specific"] and x["isolated"][f"{margin}_on_{basis}"] for x in xs)
    return out


def sensitivity(p2, log):
    fb = p2["_fitted_base_readings"]
    rows, changes = [], []
    # fitted-base readings
    groups = {}
    for k, v in fb.items():
        upd, task, m, basis = [s.strip() for s in k.split("|")]
        groups.setdefault((upd, task), {})[(m.replace("margin ", ""), basis)] = v
    for (upd, task), d in groups.items():
        ref = d[("1.0", "on_gbar")]
        for (m, basis), v in sorted(d.items()):
            if v != ref:
                b = "$\\bar g$" if basis == "on_gbar" else "$G$"
                changes.append((upd, "fitted base", task, f"{m} pt, {b}", ref, v))
    # GOOD rule on both bases
    for k, name in UPDATES:
        e = p2[k]
        ref = good_on(e, "1.0", "gbar")
        for m in MARGINS:
            for basis in ("gbar", "G"):
                g = good_on(e, m, basis)
                for task in ("T1", "T2"):
                    if g[task] is None or ref[task] is None:
                        continue
                    if g[task] != ref[task]:
                        b = "$\\bar g$" if basis == "gbar" else "$G$"
                        changes.append((k, "GOOD rule", task, f"{m} pt, {b}",
                                        "GOOD" if ref[task] else "BAD",
                                        "GOOD" if g[task] else "BAD"))
    # cross-check the stored GOOD rule (g-bar) against good_on
    gr = p2["_good_rule"]
    mism = []
    for kk, v in gr.items():
        upd, task, m = [s.strip() for s in kk.split("|")]
        g = good_on(p2[upd], m.replace("margin ", ""), "gbar")[task]
        if g is not None and ("GOOD" if g else "BAD") != v:
            mism.append(kk)
    log(f"  GOOD-rule cross-check against s2_tables: {len(mism)} mismatches {mism}")
    names = dict(UPDATES)
    for c in changes:
        rows.append(f"{names.get(c[0], c[0])} & {c[1]} & {c[2]} & {c[3]} & {c[4]} & {c[5]} \\\\")
        log(f"  reading changes: {c}")
    if not rows:
        rows = ["\\multicolumn{6}{c}{no reading changes} \\\\"]
    head = ["Update (base) & Rule & Task & Margin, basis & Reading at 1 pt, $\\bar g$ "
            "& Changes to \\\\"]
    cap = ("Sensitivity of the readings to the margin (0.5, 1 or 2 points) and to the basis of "
           "the margins ($\\bar g$, the mean per-subject gain, or $G$, the gain of the mean). "
           "Every case in which a reading differs from the one at 1 point on $\\bar g$ is listed; "
           "all other readings, including every GOOD/BAD reading, are the same in all six "
           "settings.")
    return table("tab:sensitivity", cap, "@{}lllll l@{}", head, rows, star=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default=os.path.join(HERE, "s2_results.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "latex_tables"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(a.out, "s2_latex_summary.txt"))
    log = print
    with open(a.results, encoding="utf-8") as fh:
        d = json.load(fh)
    p1, p2 = d["part1"], d["part2"]
    log(f"s2_latex.py: tables from {a.results}")
    jobs = {"part1.tex": part1, "part1_temporal.tex": part1_temporal,
            "part1_stats.tex": part1_stats}
    for fn, f in jobs.items():
        with open(os.path.join(a.out, fn), "w", encoding="utf-8") as fh:
            fh.write(f(p1, log))
        log(f"wrote {fn}")
    for fn, f in {"perlevel.tex": perlevel,
                  "perlevel_h.tex": lambda p, l: perlevel(p, l, "H"),
                  "part2_metrics.tex": part2_metrics,
                  "sensitivity.tex": sensitivity}.items():
        with open(os.path.join(a.out, fn), "w", encoding="utf-8") as fh:
            fh.write(f(p2, log))
        log(f"wrote {fn}")
    log("done")


if __name__ == "__main__":
    main()
