"""PLAN S, S2.5 (follow-up): 95% cluster-bootstrap CIs for the SOC-gain-vs-base figure.

For stock MODNet and the three fitted bases (fit-1 = ft0dec, fit-2 = ft0s1, fit-3 = ft0lr3), on the
Tier-A and H blur ladders, Task 1 (blurred truth): the gain of the mean of online SOC,
    G = 100/5 * sum_L (1 - mean MAD_soc(L) / mean MAD_base(L)),
and the base's L4 mean MAD, each with a 95% bootstrap CI that resamples foreground clusters
(Tier A: 10 foregrounds; H: 24 subjects, one per foreground), 4000 draws, seed 0.
Reads tier_{a,h}_modnet2_<base>_blur_blurtruth.json (rows_blurred: stock = base, arm2 = online SOC).
Writes s25_soc_ci.json and s25_soc_ci_summary.txt next to this script (or --out).
Run (laptop VM): python3 s25_soc_ci.py --root "$HOME/mnt/Dataset"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASES = [("stock", "stock"), ("fit-1", "ft0dec"), ("fit-2", "ft0s1"), ("fit-3", "ft0lr3")]
LADDERS = [("Tier A blur", "tier_a"), ("H blur (held-out)", "tier_h")]
DRAWS, SEED = 4000, 0


class Tee:
    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def table(rows):
    """subject -> level -> MAD, and subject -> cluster."""
    mad, cl = defaultdict(dict), {}
    for r in rows:
        mad[r["pair_key"]][int(r["level"])] = float(r["mad"])
        cl[r["pair_key"]] = r.get("fg") or r["pair_key"]
    return mad, cl


def stats(base, soc, subjects):
    b = np.array([[base[s][L] for L in range(5)] for s in subjects])
    a = np.array([[soc[s][L] for L in range(5)] for s in subjects])
    g = 100 * np.mean(1 - a.mean(0) / b.mean(0))
    return g, b[:, 4].mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    sys.stdout = Tee(os.path.join(a.out, "s25_soc_ci_summary.txt"))
    rng = np.random.default_rng(SEED)
    res = {}
    print(f"Online SOC, Task 1: G and base L4 MAD with 95% cluster-bootstrap CIs ({DRAWS} draws, seed {SEED})")
    for lname, lad in LADDERS:
        res[lname] = {}
        for bname, tag in BASES:
            fn = os.path.join(a.root, f"{lad}_modnet2_{tag}_blur_blurtruth.json")
            with open(fn, encoding="utf-8") as fh:
                rb = json.load(fh)["rows_blurred"]
            base, cl = table(rb["stock"])
            soc, _ = table(rb["arm2"])
            subjects = sorted(s for s in base if s in soc and len(base[s]) == 5 and len(soc[s]) == 5)
            clusters = defaultdict(list)
            for s in subjects:
                clusters[cl[s]].append(s)
            keys = sorted(clusters)
            g, x = stats(base, soc, subjects)
            boot = []
            for _ in range(DRAWS):
                pick = rng.choice(len(keys), len(keys), replace=True)
                subs = [s for i in pick for s in clusters[keys[i]]]
                boot.append(stats(base, soc, subs))
            boot = np.array(boot)
            gl, gh = np.percentile(boot[:, 0], [2.5, 97.5])
            xl, xh = np.percentile(boot[:, 1], [2.5, 97.5])
            res[lname][bname] = {"G": round(float(g), 2), "G_ci": [round(float(gl), 2), round(float(gh), 2)],
                                 "base_L4": round(float(x), 2), "base_L4_ci": [round(float(xl), 2), round(float(xh), 2)],
                                 "subjects": len(subjects), "clusters": len(keys), "file": os.path.basename(fn)}
            print(f"  {lname:18s} {bname:6s} G {g:6.2f} [{gl:6.2f}, {gh:6.2f}]  base L4 MAD {x:6.2f}"
                  f" [{xl:6.2f}, {xh:6.2f}]  ({len(subjects)} subjects, {len(keys)} clusters)")
    with open(os.path.join(a.out, "s25_soc_ci.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("wrote s25_soc_ci.json")


if __name__ == "__main__":
    main()
