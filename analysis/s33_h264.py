"""PLAN S3.3 (tasks.md 2026-12-04): the H.264 ladders on H, analysed with s2_tables' functions.

No inference. Reads the result JSONs of run_s33.ps1 in the Dataset folder and writes
    s33_results.json, s33_summary.txt     next to this script (or --out).

Ladders: h264 (libx264 CRF at 4:4:4, calibrated on Tier A's pilot clips: CRF 6/15/18/20) and
h264_420 (the same CRFs at 4:2:0, not recalibrated). L0 is the clean clip in both, so the
4:2:0 penalty at a level = MAD(h264_420) / MAD(h264). Ground truth is the sharp alpha (a codec
does not change the scene), so there is one task.
PART I: s2_tables.part1 on the six stock models (RVM MNv3's stock = the GRU-TTT run's stock arm).
PART II: s2_tables.analyse_arms for GRU-TTT (stock MNv3, rule "rvm") and online SOC on fit-1
(rule "modnet"). On H every subject has its own foreground, so the clustered test = subject test.
Run (laptop VM): python3 s33_h264.py --root "$HOME/mnt/Dataset"
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import s2_tables as s2

HERE = os.path.dirname(os.path.abspath(__file__))
LADDERS = ("h264", "h264_420")
MODELS = [("RVM MobileNetV3", "tier_h_q_corr_{c}.json", "arm:stock"),
          ("RVM ResNet-50", "tier_h_stock_rvmr50_{c}.json", "rows"),
          ("MODNet", "tier_h_stock_modnet_{c}.json", "rows"),
          ("VMFormer", "tier_h_stock_vmformer_{c}.json", "rows"),
          ("BGMv2, base", "tier_h_stock_bgmv2_{c}.json", "rows"),
          ("MatAnyone", "tier_h_stock_matanyone_t50_{c}.json", "rows")]
UPDATES = [("GRU-TTT, stock MNv3", "tier_h_q_corr_{c}.json", s2.CONTROLS, "rvm"),
           ("Online SOC, fit-1", "tier_h_modnet2_ft0dec_{c}.json", s2.MODNET_CONTROLS, "modnet")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    sys.stdout = s2.Tee(os.path.join(a.out, "s33_summary.txt"))
    s2.PART1 = {m: {c: (f.format(c=c), k) for c in LADDERS} for m, f, k in MODELS}
    p1 = s2.part1(a.root, np.random.default_rng(0))
    res = {"part1": p1, "part2": {}}
    print("PART I (H, 24 subjects): MAD L0..L4, L4 increase [95% cluster CI], L4>L0 subjects")
    for m, _, _ in MODELS:
        for c in LADDERS:
            e = p1[m][c]
            if "missing" in e:
                print(f"  {m:16s} {c:9s} MISSING {e['missing']}")
                continue
            st = e["sign_test"]
            print(f"  {m:16s} {c:9s} " + " ".join(f"{x:6.2f}" for x in e["mad"])
                  + f"  +{e['increase_pct']:6.1f}% {e['increase_pct_ci95']}  {st['increases']}/{st['n']}"
                  f" p {st['p']:.4f}  dtSSD +{e.get('dtssd_increase_pct', float('nan')):.1f}%")
        e4, e2 = p1[m].get("h264", {}), p1[m].get("h264_420", {})
        if "mad" in e4 and "mad" in e2:
            ratio = [b / x for x, b in zip(e4["mad"], e2["mad"])]
            mult = e2["increase_abs"] / e4["increase_abs"] if e4["increase_abs"] > 0 else float("nan")
            res["part1"][m]["penalty_420"] = {"ratio_per_level": [round(r, 4) for r in ratio],
                                              "growth_multiplier": round(mult, 3)}
            print(f"  {'':16s} 4:2:0 / 4:4:4 per level " + " ".join(f"{r:.3f}" for r in ratio)
                  + f"; L0->L4 growth x{mult:.2f}")
    print("\nPART II: G (gain of the mean, pts) per level and mean; g-bar; level test; controls (g-bar margin)")
    for lab, f, ctl, kind in UPDATES:
        for c in LADDERS:
            path = os.path.join(a.root, f.format(c=c))
            js = s2.load(path)
            arms = {k: v["rows"] for k, v in js["arms"].items()}
            out = s2.analyse_arms(arms, "stock", "arm2", ctl, kind)
            res["part2"][f"{lab} / {c}"] = out
            lt = out["level_test"]
            print(f"  {lab:20s} {c:9s} G " + " ".join(f"{out['G_per_level'][l]:5.1f}" for l in sorted(out['G_per_level']))
                  + f" | mean {out['G']:5.1f}  g-bar {out['gbar']:5.1f}  dtSSD G {out.get('G_dtssd', float('nan')):5.1f}")
            print(f"  {'':30s} level test {lt['increases']}/{lt['n']} p {lt['p']:.4f} (clusters "
                  f"{lt['cluster_increases']}/{lt['clusters']} p {lt['cluster_p']:.4f}); rho {out['level_rho']:+.3f};"
                  f" R_top {out['R_top']:.4f}; shift-specific {out['shift_specific']}")
            print(f"  {'':30s} control margins (g-bar): "
                  + ", ".join(f"{k} {v['on_gbar']:+.1f}" for k, v in out["control_margins"].items())
                  + f"; isolated at 1 pt {out['isolated']['1.0_on_gbar']}")
    with open(os.path.join(a.out, "s33_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("\nwrote s33_results.json, s33_summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
