"""PLAN P: re-score blur-ladder predictions against the BLURRED alpha (tasks.md 2026-11-23).

WHY
    The blur ladders were scored against the sharp clean alpha. A whole-frame blur makes
    blur(alpha) the matte consistent with the captured image, and RVM, VMFormer and
    MatAnyone are trained with exactly that target (their augmentation blurs pha with the
    frame). A perfect matte of the blurred image scores 0.57 / 1.16 / 1.77 / 2.26 MAD at
    L1..L4 of Tier A against the sharp truth, more than most models' whole L0->L4 increase.
    This tool scores the predictions already on disk against both truths and repeats each
    result file's own analysis with the blurred truth. No inference; CPU only (numpy).

WHAT IT DOES, per result JSON (run_arms, run_stock_models or modnet_part2 format)
    1. Finds each arm's prediction folder (the naming each script uses).
    2. Scores every clip against the sharp truth AND blur(truth) with the clip-variant's own
       blur length (apply_capture_shift._motion_blur on float alpha, never quantised),
       same frame pairing, warmup and metric definitions (MAD, MSE x1e3; dtSSD x1e2) as
       validate_spectrum.score.
    3. INTEGRITY: the sharp-truth MAD must reproduce the JSON's own per-clip MAD within 1e-4
       relative for every clip. run_arms rewrites `<spectrum>_pred_<arm>` on every run, so a
       later experiment may have overwritten an arm's predictions; such arms are marked
       STALE and left out (they need re-running, not re-scoring).
    4. Re-runs the file's analysis on the blurred-truth rows: run_stock_models.degradation
       for a stock-model file; run_arms.analyse (+ modnet_part2.modnet_rule for MODNet
       part II files) for an arms file.

USAGE
    python rescore_blur.py --json D:/.../tier_a_full_blur.json D:/.../tier_a_stock_vmformer_blur.json ...
    -> writes <json>_blurtruth.json next to each input and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional

import cv2
import numpy as np

from apply_capture_shift import _motion_blur
from run_arms import analyse
from run_stock_models import degradation
from validate_spectrum import clip_dirs, log

TOL = 1e-4


def read_alpha(path: str) -> np.ndarray:
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0


def blur_alpha(a: np.ndarray, param) -> np.ndarray:
    if param is None:
        return a
    return _motion_blur(a[..., None].astype(np.float64), float(param))[..., 0].astype(np.float32)


def score_both(true_dir: str, pred_dir: str, param, warmup: int) -> Dict[str, Dict[str, float]]:
    """validate_spectrum.score's loop, in numpy, against the sharp and the blurred truth."""
    names, preds = sorted(os.listdir(true_dir)), sorted(os.listdir(pred_dir))
    if len(names) != len(preds):
        raise RuntimeError(f"{len(names)} truth frames, {len(preds)} predictions in {pred_dir}")
    acc = {k: {"mad": [], "mse": [], "dtssd": []} for k in ("sharp", "blurred")}
    prev = {"sharp": None, "blurred": None}
    for i, (n, pn) in enumerate(zip(names, preds)):
        p = read_alpha(os.path.join(pred_dir, pn))
        t_sharp = read_alpha(os.path.join(true_dir, n))
        for k, t in (("sharp", t_sharp), ("blurred", blur_alpha(t_sharp, param))):
            d = p - t
            acc[k]["mad"].append(float(np.abs(d).mean() * 1e3))
            acc[k]["mse"].append(float((d ** 2).mean() * 1e3))
            if i > 0:
                pp, pt = prev[k]
                dt = (p - pp) - (t - pt)
                acc[k]["dtssd"].append(float(np.sqrt((dt ** 2).sum() / t.size) * 1e2))
            prev[k] = (p, t)
    out = {}
    for k, ms in acc.items():
        out[k] = {}
        for m, v in ms.items():
            cut = warmup if m != "dtssd" else max(0, warmup - 1)
            kept = v[cut:] if cut < len(v) else v
            out[k][m] = float(sum(kept) / len(kept))
    return out


def arm_dirs(js: dict, path: str) -> Dict[str, Optional[str]]:
    """Map each arm of a result file to its prediction folder (None = not run, a copy)."""
    sp = js["spectrum"].rstrip("/\\")
    if "rows" in js:                                            # run_stock_models
        return {"stock": f"{sp}_pred_{js['model']}{js.get('pred_suffix', '')}"}
    if js.get("model") == "modnet":                             # modnet_part2
        # PLAN S3 (2026-12-03): modnet_part2 now records its "tag"; older files are named
        # <tier>_modnet2_<tag>_<condition>[_<suffix>].json (e.g. _blur_ascent.json).
        m = re.search(r"_modnet2_(.+?)_(blur|noise|jpeg)(?:_[A-Za-z0-9]+)?\.json$",
                      os.path.basename(path))
        tag = js.get("tag") or (m.group(1) if m else "stock")
        return {name: (None if "not run" in a.get("arm", "") else
                       f"{sp}_pred_modnet2_{tag}_{a['arm']}")
                for name, a in js["arms"].items()}
    tag = js.get("pred_tag") or ""                             # run_arms (PLAN Q tags)
    pre = f"{sp}_pred_{tag}_" if tag else f"{sp}_pred_"
    return {name: (None if "not run" in str(a.get("arm", "")) else pre + name)
            for name, a in js["arms"].items()}


def rescore(path: str, warmup_default: int = 10, overrides: Dict[str, str] = None) -> dict:
    with open(path, encoding="utf-8") as fh:
        js = json.load(fh)
    if js.get("condition") != "blur":
        raise SystemExit(f"{path}: condition {js.get('condition')!r}, not blur")
    with open(os.path.join(js["spectrum"], "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    subset, truth_root = man["subset"], js.get("truth_root") or man["truth_root"]
    meta = {c["clip"]: c for c in man["clips"]}
    fg_of = {c["source_clip"]: c["foreground_clip"] for c in man["clips"]
             if c.get("foreground_clip")}
    warmup = js.get("warmup", warmup_default)
    src_arms = {"stock": {"rows": js["rows"]}} if "rows" in js else js["arms"]
    dirs = arm_dirs(js, path)
    for name, d in (overrides or {}).items():                  # PLAN Q: --arm-dir NAME=DIR
        if name in dirs:
            dirs[name] = js["spectrum"].rstrip("/\\") + "_pred_" + d if os.sep not in d \
                and "/" not in d else d
    arms, report = {}, {}
    for name, a in src_arms.items():
        d = dirs.get(name)
        if d is None:
            report[name] = {"status": "copy of stock (not run)"}
            continue
        if not os.path.isdir(d):
            report[name] = {"status": "MISSING", "dir": d}
            continue
        ref = {r["clip"]: r["mad"] for r in a["rows"]}
        rows, worst = [], 0.0
        try:
            for clip in clip_dirs(os.path.join(js["spectrum"], subset)):
                m = meta[clip]
                s = score_both(os.path.join(truth_root, subset, m["source_clip"], "pha"),
                               os.path.join(d, subset, clip, "pha"), m["param"], warmup)
                worst = max(worst, abs(s["sharp"]["mad"] / ref[clip] - 1))
                if worst > TOL:
                    break                       # overwritten by a later run: stop early
                rows.append({"clip": clip, "level": m["level"], "pair_key": m["source_clip"],
                             "fg": m.get("foreground_clip"), **s["blurred"],
                             "mad_sharp": s["sharp"]["mad"]})
        except (RuntimeError, KeyError, FileNotFoundError) as exc:
            report[name] = {"status": "STALE", "dir": d, "why": str(exc)[:200]}
            continue
        ok = worst <= TOL
        report[name] = {"status": "ok" if ok else "STALE", "dir": d,
                        "max_rel_sharp_vs_json": worst}
        if ok:
            arms[name] = {"rows": rows}
        log(f"  {os.path.basename(path)} {name}: {report[name]['status']} "
            f"(max rel {worst:.1e})")
    for name, r in report.items():                              # modnet's capacity copy
        if r["status"].startswith("copy") and "stock" in arms:
            arms[name] = arms["stock"]
    out = {"source": path, "truth": "blur(alpha) with each clip-variant's own length",
           "arms": report, "overrides": overrides or {}}
    if "rows" in js:
        if "stock" in arms:
            out["degradation_blurred"] = degradation(arms["stock"]["rows"])
            out["degradation_sharp"] = js.get("degradation")
            out["rows_blurred"] = arms["stock"]["rows"]
    elif "stock" in arms:
        out["analysis_blurred"] = an = analyse(arms, fg_of)
        out["rows_blurred"] = {k: v["rows"] for k, v in arms.items()}
        if js.get("model") == "modnet" and "arm2" in arms:
            from modnet_part2 import modnet_rule
            out["modnet_rule_blurred"] = modnet_rule(an)
    else:
        out["note"] = "stock arm stale or missing: no analysis possible"
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", nargs="+", required=True, help="blur result files")
    ap.add_argument("--arm-dir", action="append", default=[], metavar="NAME=DIR",
                    help="use DIR for arm NAME (a bare name means <spectrum>_pred_<DIR>); "
                         "the integrity check still applies")
    ap.add_argument("--suffix", default="_blurtruth", help="output file suffix")
    args = ap.parse_args()
    overrides = dict(x.split("=", 1) for x in args.arm_dir)
    summary: List[str] = []
    for path in args.json:
        log(f"[rescore] {path}")
        try:
            res = rescore(path, overrides=overrides)
        except Exception as exc:  # noqa: BLE001  one bad file must not stop the batch
            summary.append(f"{os.path.basename(path)}: FAILED ({type(exc).__name__}: {exc})")
            log(f"  FAILED: {exc}")
            continue
        dst = os.path.splitext(path)[0] + args.suffix + ".json"
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        stale = [a for a, r in res["arms"].items() if r["status"] not in ("ok",)
                 and not r["status"].startswith("copy")]
        d = res.get("degradation_blurred")
        head = (f"L0 {d['per_level']['0']['mad'][0]:.3f} top +{d['increase_at_top_pct']}% "
                f"paired {d['paired_increase']['increases']}/{d['paired_increase']['n']}"
                if d else res.get("analysis_blurred", {}).get("verdict", res.get("note", "")))
        summary.append(f"{os.path.basename(path)}: {head}"
                       + (f"; STALE/MISSING: {', '.join(stale)}" if stale else ""))
        log(f"[ok] {dst}")
    log("\nSUMMARY (blurred truth)")
    for s in summary:
        log("  " + s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
