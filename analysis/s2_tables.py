"""PLAN S, S2.1-S2.3: tables and statistics for the Paper-1 revision, from result files on disk.

No inference. Reads the result JSONs in the Dataset folder and writes
    s2_results.json        every number below, machine-readable
    s2_summary.txt         the human-readable summary (also printed)
next to this script (or --out).

PART I (six stock models)
    per ladder and task: mean MAD, MSE, dtSSD (and Grad, Conn where scored) at L0..L4; relative and
    absolute L0->L4 increase; paired sign test over subjects (L4 > L0); the same test with subjects
    merged by foreground (clusters); a 95% cluster-bootstrap CI of the relative MAD increase
    (resampling foregrounds, 4000 draws, seed 0); Spearman rho of level vs MAD over subject-level pairs.
PART II (test-time updates)
    per file, task and arm: G per level and averaged (gain of the mean, points) and g-bar (mean
    per-subject gain); dtSSD and MSE gains where the arm was scored with them; level test (paired and
    clustered); a subject-level overall test (one value per subject: its mean gain over levels) in
    place of the 120-pair test; control margins computed on g-bar AND on G; the readings
    (shift-specific, isolated, GOOD, EXPLAINED/NOT EXPLAINED/PARTIAL) at margins 0.5, 1 and 2 points.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONTROLS = ("arm6a_ascent", "arm6b_shuffled", "arm6c_stats", "arm6e_random")
C2_CONTROLS = ("arm6a_ascent", "arm6b_shuffled", "arm6c_stats")
MODNET_CONTROLS = ("arm6a_ascent", "arm6e_random")
METRICS = ("mad", "mse", "dtssd", "grad", "conn")


class Tee:
    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


# ----------------------------------------------------------------------------- statistics
def p_sign(k: int, n: int) -> float:
    """One-sided sign test, P(X >= k) for X ~ Bin(n, 1/2)."""
    if n == 0:
        return 1.0
    return float(sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def rank(a):
    a = np.asarray(a, float)
    order = a.argsort()
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in np.unique(a):                       # average ranks for ties
        idx = a == v
        r[idx] = r[idx].mean()
    return r


def spearman(x, y) -> float:
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def sign_test(diffs: dict, cluster_of: dict) -> dict:
    """diffs: subject -> d. Paired test over subjects, and over clusters of mean d."""
    d = [v for v in diffs.values() if v != 0]
    k = sum(1 for v in d if v > 0)
    cl = defaultdict(list)
    for s, v in diffs.items():
        cl[cluster_of.get(s, s)].append(v)
    cm = [float(np.mean(v)) for v in cl.values()]
    cmn = [v for v in cm if v != 0]
    kc = sum(1 for v in cmn if v > 0)
    return {"increases": k, "n": len(d), "p": round(p_sign(k, len(d)), 6),
            "clusters": len(cm), "cluster_increases": kc, "cluster_p": round(p_sign(kc, len(cmn)), 6)}


# ----------------------------------------------------------------------------- loading
def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def by_subject_level(rows):
    """rows -> {(subject, level): row}, plus subject -> foreground."""
    out, fg = {}, {}
    for r in rows:
        s = r.get("pair_key") or r["clip"]
        out[(s, int(r["level"]))] = r
        fg[s] = r.get("fg") or s
    return out, fg


# ----------------------------------------------------------------------------- part I
PART1 = {   # label -> {ladder/task: (file, key)}; key "rows" or "rows_blurred" (blur T1)
    "RVM MobileNetV3": {"blur_T1": ("tier_a_full_blur_blurtruth.json", "rb:stock"),
                        "blur_T2": ("tier_a_full_blur.json", "arm:stock"),
                        "noise": ("tier_a_full_noise.json", "arm:stock"),
                        "jpeg444": ("tier_a_full_jpeg.json", "arm:stock"),
                        "jpeg420": ("tier_a_stock_rvm_jpeg420.json", "rows"),
                        "H_T1": ("tier_h_full_blur_blurtruth.json", "rb:stock"),
                        "H_T2": ("tier_h_full_blur.json", "arm:stock")},
    "RVM ResNet-50": {"blur_T1": ("tier_a_q_r50_blur_blurtruth.json", "rb:stock"),
                      "blur_T2": ("tier_a_q_r50_blur.json", "arm:stock"),
                      "noise": ("tier_a_stock_rvmr50_noise.json", "rows"),
                      "jpeg444": ("tier_a_stock_rvmr50_jpeg.json", "rows"),
                      "jpeg420": ("tier_a_stock_rvmr50_jpeg420.json", "rows"),
                      "H_T1": ("tier_h_q_r50_blur_blurtruth.json", "rb:stock"),
                      "H_T2": ("tier_h_q_r50_blur.json", "arm:stock")},
}
for lab, tag in (("MODNet", "modnet"), ("VMFormer", "vmformer"), ("BGMv2, base", "bgmv2"),
                 ("MatAnyone", "matanyone_t50")):
    PART1[lab] = {"blur_T1": (f"tier_a_stock_{tag}_blur_blurtruth.json", "rb:stock"),
                  "blur_T2": (f"tier_a_stock_{tag}_blur.json", "rows"),
                  "noise": (f"tier_a_stock_{tag}_noise.json", "rows"),
                  "jpeg444": (f"tier_a_stock_{tag}_jpeg.json", "rows"),
                  "jpeg420": (f"tier_a_stock_{tag}_jpeg420.json", "rows"),
                  "H_T1": (f"tier_h_stock_{tag}_blur_blurtruth.json", "rb:stock"),
                  "H_T2": (f"tier_h_stock_{tag}_blur.json", "rows")}


def rows_of(js, key, arm="stock"):
    if key == "rows":
        return js["rows"]
    if key == "auto":
        return js["rows"] if "rows" in js else js["arms"][arm]["rows"]
    if key.startswith("arm:"):
        return js["arms"][key[4:]]["rows"]
    if key.startswith("rb:"):
        rb = js.get("rows_blurred")
        return rb[key[3:]] if isinstance(rb, dict) else rb
    raise KeyError(key)


def part1(root, rng):
    res = {}
    for model, ladders in PART1.items():
        res[model] = {}
        for lad, (fn, key) in ladders.items():
            path = os.path.join(root, fn)
            if not os.path.isfile(path):
                res[model][lad] = {"missing": fn}
                continue
            try:
                rows = rows_of(load(path), key)
            except (KeyError, TypeError):
                rows = None
            if not rows:
                res[model][lad] = {"missing": fn + " (no usable rows)"}
                continue
            sl, fg = by_subject_level(rows)
            subs = sorted({s for s, _ in sl})
            levels = sorted({l for _, l in sl})
            lo, hi = levels[0], levels[-1]
            ent = {"file": fn, "subjects": len(subs), "foregrounds": len(set(fg.values()))}
            for m in METRICS:
                if all(m in sl[k] for k in sl):
                    ent[m] = [round(float(np.mean([sl[(s, l)][m] for s in subs])), 5) for l in levels]
            mad0, mad4 = ent["mad"][0], ent["mad"][-1]
            ent["increase_pct"] = round(100 * (mad4 / mad0 - 1), 2)
            ent["increase_abs"] = round(mad4 - mad0, 4)
            for m in ("mse", "dtssd"):
                if m in ent:
                    ent[f"{m}_increase_pct"] = round(100 * (ent[m][-1] / ent[m][0] - 1), 2)
            diffs = {s: sl[(s, hi)]["mad"] - sl[(s, lo)]["mad"] for s in subs}
            ent["sign_test"] = sign_test(diffs, fg)
            ent["spearman_rho"] = round(spearman([l for (_, l) in sl], [sl[k]["mad"] for k in sl]), 4)
            # cluster bootstrap over foregrounds
            fgs = sorted(set(fg.values()))
            members = {f: [s for s in subs if fg[s] == f] for f in fgs}
            boot = []
            for _ in range(4000):
                pick = [s for f in rng.choice(fgs, len(fgs)) for s in members[f]]
                a0 = np.mean([sl[(s, lo)]["mad"] for s in pick])
                a4 = np.mean([sl[(s, hi)]["mad"] for s in pick])
                boot.append(100 * (a4 / a0 - 1))
            ent["increase_pct_ci95"] = [round(float(np.percentile(boot, 2.5)), 1),
                                        round(float(np.percentile(boot, 97.5)), 1)]
            res[model][lad] = ent
    return res


# ----------------------------------------------------------------------------- part II
PART2 = [   # (label, ladder, file, base arm, update arm, controls, kind)
    ("GRU-TTT, stock MNv3", "A", "tier_a_q_corr_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT, stock MNv3", "H", "tier_h_q_corr_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT seed 1", "A", "tier_a_q_s1_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT seed 1", "H", "tier_h_q_s1_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT seed 2", "A", "tier_a_q_s2_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT seed 2", "H", "tier_h_q_s2_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT, stock R50", "A", "tier_a_q_r50_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT, stock R50", "H", "tier_h_q_r50_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT, fitted RVM", "A", "tier_a_q_ft0_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("GRU-TTT, fitted RVM", "H", "tier_h_q_ft0_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("Pixel-TTT, stock MNv3", "A", "tier_a_q_pixel_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("Pixel-TTT, stock MNv3", "H", "tier_h_q_pixel_blur", "stock", "arm2", CONTROLS, "rvm"),  # S3.1a
    ("Pixel-TTT, fitted RVM", "A", "tier_a_stage2_ft0_pixel_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("Pixel-TTT, fitted RVM", "H", "tier_h_stage2_ft0_pixel_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("Joint GRU-TTT", "A", "tier_a_q_jt_blur", "stock", "arm2", CONTROLS, "rvm"),
    ("Joint GRU-TTT", "H", "tier_h_q_jt_blur", "stock", "arm2", CONTROLS, "rvm"),
]
for base, tag in (("stock", "stock"), ("fit-1", "ft0dec"), ("fit-2", "ft0s1"), ("fit-3", "ft0lr3")):
    for lad in ("a", "h"):
        PART2.append((f"Online SOC, {base}", lad.upper(), f"tier_{lad}_modnet2_{tag}_blur",
                      "stock", "arm2", MODNET_CONTROLS, "modnet"))
    for cond in ("noise", "jpeg"):
        PART2.append((f"Online SOC, {base}", f"A-{cond}", f"tier_a_modnet2_{tag}_{cond}",
                      "stock", "arm2", MODNET_CONTROLS, "modnet"))


def gains(base_rows, upd_rows, metric="mad"):
    b, fg = by_subject_level(base_rows)
    u, _ = by_subject_level(upd_rows)
    keys = sorted(k for k in b if k in u and metric in b[k] and metric in u[k])
    if not keys:
        return None
    levels = sorted({l for _, l in keys})
    subs = sorted({s for s, _ in keys})
    g = {k: 1 - u[k][metric] / b[k][metric] for k in keys}
    G = {l: 1 - np.mean([u[(s, l)][metric] for s in subs]) / np.mean([b[(s, l)][metric] for s in subs])
         for l in levels}
    gbar = {l: float(np.mean([g[(s, l)] for s in subs])) for l in levels}
    return {"g": g, "G": G, "gbar": gbar, "levels": levels, "subs": subs, "fg": fg}


def analyse_arms(arms_rows, base, upd, controls, kind):
    """arms_rows: arm -> rows. Returns the numbers and readings for one file and task."""
    out = {}
    m = gains(arms_rows[base], arms_rows[upd])
    if m is None:
        return {"error": "no comparable rows"}
    lv, subs, fg, g = m["levels"], m["subs"], m["fg"], m["g"]
    lo, hi = lv[0], lv[-1]
    out["G_per_level"] = {l: round(100 * m["G"][l], 2) for l in lv}
    out["G"] = round(100 * float(np.mean(list(m["G"].values()))), 2)
    out["gbar_per_level"] = {l: round(100 * m["gbar"][l], 2) for l in lv}
    out["gbar"] = round(100 * float(np.mean(list(m["gbar"].values()))), 2)
    for met in ("dtssd", "mse"):
        mm = gains(arms_rows[base], arms_rows[upd], met)
        if mm:
            out[f"G_{met}"] = round(100 * float(np.mean(list(mm["G"].values()))), 2)
            out[f"G_{met}_per_level"] = {l: round(100 * mm["G"][l], 2) for l in mm["levels"]}
    out["level_test"] = sign_test({s: g[(s, hi)] - g[(s, lo)] for s in subs}, fg)
    out["level_rho"] = round(spearman([l for (_, l) in g], list(g.values())), 4)
    out["subject_overall_test"] = sign_test(
        {s: float(np.mean([g[(s, l)] for l in lv])) for s in subs}, fg)
    upd_mad_hi = np.mean([r["mad"] for r in arms_rows[upd] if int(r["level"]) == hi])
    base_mad_hi = np.mean([r["mad"] for r in arms_rows[base] if int(r["level"]) == hi])
    out["R_top"] = round(float(upd_mad_hi / base_mad_hi), 4)
    margins = {}
    for c in controls:
        if c in arms_rows:
            mc = gains(arms_rows[base], arms_rows[c])
            margins[c] = {"on_gbar": round(out["gbar"] - 100 * float(np.mean(list(mc["gbar"].values()))), 2),
                          "on_G": round(out["G"] - 100 * float(np.mean(list(mc["G"].values()))), 2)}
    out["control_margins"] = margins
    lt = out["level_test"]
    if kind == "rvm":
        shift = lt["p"] < 0.05 and out["level_rho"] > 0 and out["R_top"] < 0.98
    else:
        shift = lt["p"] < 0.05
    shift = shift and lt["cluster_p"] < 0.05
    out["shift_specific"] = bool(shift)
    out["isolated"] = {}
    for mg in (0.5, 1.0, 2.0):
        for basis in ("on_gbar", "on_G"):
            present = [c for c in controls if c in margins]
            out["isolated"][f"{mg}_{basis}"] = bool(present) and all(
                margins[c][basis] > mg for c in present)
    return out


def part2(root):
    res = {}
    for label, lad, fn, base, upd, controls, kind in PART2:
        for task, suffix in (("T2", ""), ("T1", "_blurtruth")):
            if "noise" in lad or "jpeg" in lad:
                if task == "T1":
                    continue
                task = "clean-truth"
            path = os.path.join(root, fn + suffix + ".json")
            if not os.path.isfile(path):
                res.setdefault(label, {})[f"{lad}/{task}"] = {"missing": fn + suffix}
                continue
            js = load(path)
            if suffix:
                arms_rows = js.get("rows_blurred") or {}
            else:
                arms_rows = {a: v["rows"] for a, v in js["arms"].items() if "rows" in v}
            # PLAN S3.1b: arms run later into <file>_ascent[_blurtruth].json join this file's
            # arms, if that file's stock rows reproduce this file's stock rows exactly.
            comp = os.path.join(root, fn + "_ascent" + suffix + ".json")
            if os.path.isfile(comp):
                cj = load(comp)
                extra = (cj.get("rows_blurred") or {}) if suffix else \
                    {a: v["rows"] for a, v in cj["arms"].items() if "rows" in v}
                same = ("stock" in extra and "stock" in arms_rows and
                        {r["clip"]: r["mad"] for r in extra["stock"]} ==
                        {r["clip"]: r["mad"] for r in arms_rows["stock"]})
                if same:
                    for a, rows in extra.items():
                        arms_rows.setdefault(a, rows)
                else:
                    print(f"WARNING: {os.path.basename(comp)} stock rows differ; not merged")
            if base not in arms_rows or upd not in arms_rows:
                res.setdefault(label, {})[f"{lad}/{task}"] = {"missing arms": sorted(arms_rows)}
                continue
            ent = analyse_arms(arms_rows, base, upd, controls, kind)
            ent["file"] = os.path.basename(path)
            res.setdefault(label, {})[f"{lad}/{task}"] = ent
    # fitted-base readings (EXPLAINED rule) at each margin, both bases of comparison
    readings = {}
    for label in ("GRU-TTT, fitted RVM", "Pixel-TTT, fitted RVM", "Online SOC, fit-1",
                  "Online SOC, fit-2", "Online SOC, fit-3"):
        for task in ("T1", "T2"):
            ents = [res.get(label, {}).get(f"{lad}/{task}") for lad in ("A", "H")]
            if not all(e and "G" in e for e in ents):
                continue
            for mg in (0.5, 1.0, 2.0):
                for basis in ("on_gbar", "on_G"):
                    gain_key = "gbar" if basis == "on_gbar" else "G"
                    expl = [e[gain_key] <= mg or not e["isolated"][f"{mg}_{basis}"] for e in ents]
                    notx = [e[gain_key] > mg and e["isolated"][f"{mg}_{basis}"] for e in ents]
                    r = ("EXPLAINED" if all(expl) else "NOT EXPLAINED" if all(notx) else "PARTIAL")
                    readings[f"{label} | {task} | margin {mg} | {basis}"] = r
    res["_fitted_base_readings"] = readings
    good = {}
    for label in ("GRU-TTT, stock MNv3", "GRU-TTT seed 1", "GRU-TTT seed 2", "GRU-TTT, stock R50",
                  "GRU-TTT, fitted RVM", "Online SOC, stock", "Online SOC, fit-1", "Online SOC, fit-2",
                  "Online SOC, fit-3"):
        for task in ("T1", "T2"):
            ents = [res.get(label, {}).get(f"{lad}/{task}") for lad in ("A", "H")]
            if not all(e and "G" in e for e in ents):
                continue
            ctrl = C2_CONTROLS if label.startswith("GRU") else MODNET_CONTROLS
            for mg in (0.5, 1.0, 2.0):
                ok = all(e["shift_specific"] and all(
                    e["control_margins"].get(c, {"on_gbar": 99})["on_gbar"] > mg for c in ctrl
                    if c in e["control_margins"]) for e in ents)
                good[f"{label} | {task} | margin {mg}"] = "GOOD" if ok else "BAD"
    res["_good_rule"] = good
    return res


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the Dataset folder with the result JSONs")
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.stdout = Tee(os.path.join(args.out, "s2_summary.txt"))
    rng = np.random.default_rng(0)
    p1 = part1(args.root, rng)
    p2 = part2(args.root)
    with open(os.path.join(args.out, "s2_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"part1": p1, "part2": p2}, fh, indent=1, default=str)

    print("PART I  (L0 -> L4; MAD rel. increase [95% cluster-bootstrap CI]; abs; dtSSD and MSE rel.;"
          " sign test subjects / clusters; rho)")
    for model, lads in p1.items():
        print(f"  {model}")
        for lad, e in lads.items():
            if "missing" in e:
                print(f"    {lad:8s} MISSING {e['missing']}")
                continue
            st = e["sign_test"]
            print(f"    {lad:8s} MAD {e['mad'][0]:.3f}->{e['mad'][-1]:.3f} +{e['increase_pct']:.1f}% "
                  f"{e['increase_pct_ci95']} (+{e['increase_abs']:.2f}) | dtSSD "
                  f"{e.get('dtssd_increase_pct', float('nan')):+.1f}% MSE {e.get('mse_increase_pct', float('nan')):+.1f}%"
                  f" | {st['increases']}/{st['n']} p={st['p']:.4f}; clusters {st['cluster_increases']}/"
                  f"{st['clusters']} p={st['cluster_p']:.4f} | rho {e['spearman_rho']:.3f}")
    print("\nPART II  (G and g-bar in points; level test subjects/clusters; subject-level overall test;"
          " dtSSD gain)")
    for label, ents in p2.items():
        if label.startswith("_"):
            continue
        print(f"  {label}")
        for k, e in ents.items():
            if "G" not in e:
                print(f"    {k:14s} {e}")
                continue
            lt, ot = e["level_test"], e["subject_overall_test"]
            marg = ", ".join(f"{c[6:]} {v['on_gbar']:+.1f}/{v['on_G']:+.1f}" for c, v in e["control_margins"].items())
            print(f"    {k:14s} G {e['G']:6.2f} g {e['gbar']:6.2f} | per level G {list(e['G_per_level'].values())}"
                  f" | level {lt['increases']}/{lt['n']} p={lt['p']:.3f}, cl {lt['cluster_increases']}/{lt['clusters']}"
                  f" p={lt['cluster_p']:.3f}, rho {e['level_rho']:+.3f} | overall {ot['increases']}/{ot['n']}"
                  f" p={ot['p']:.3f}, cl {ot['cluster_increases']}/{ot['clusters']} p={ot['cluster_p']:.3f}"
                  f" | dtSSD G {e.get('G_dtssd', 'n/a')} MSE G {e.get('G_mse', 'n/a')}"
                  f" | margins g/G: {marg}")
    print("\nFITTED-BASE READINGS by margin and basis")
    for k, v in p2["_fitted_base_readings"].items():
        print(f"  {k}: {v}")
    print("\nGOOD RULE by margin (g-bar basis)")
    for k, v in p2["_good_rule"].items():
        print(f"  {k}: {v}")
    print(f"\nwrote {os.path.join(args.out, 's2_results.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
