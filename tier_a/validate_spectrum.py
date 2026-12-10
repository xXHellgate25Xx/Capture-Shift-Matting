"""Decide whether the graded spectrum is a SHIFT axis, using stock RVM alone.

WHY THIS EXISTS
    `grade_backgrounds.py` ordered TCB's categories by distance from RVM's training
    backgrounds. That ordering is a hypothesis: it says these backgrounds are further from
    what the model saw, not that the model does worse on them. A distance can rank
    perfectly and still be irrelevant to matting.

    This runs arm 1 -- stock RVM, no TTT, no training -- across all levels and asks
    whether error actually rises. It is deliberately the cheapest possible test of the
    most load-bearing assumption in RQ3, and it runs BEFORE any of the six arms, because
    if the axis is not a shift axis then every arm scored against it measures nothing.

    It also produces the arm-1 reference numbers the experiment matrix needs anyway, so
    the cost is not additional.

PRE-REGISTERED DECISION RULE -- read before looking at the output
    Primary: per-clip alpha MAD against level.
      VALIDATED   Spearman rho > 0 with sign-test p < 0.05, AND per-level means
                  non-decreasing apart from at most one inversion.
      AMBIGUOUS   rho > 0 but the sign test fails, or more than one inversion.
      REFUTED     rho <= 0. The ordering ranks something that does not affect matting.
                  Do NOT re-weight the statistic until it produces a rising curve; that is
                  fitting the axis to the desired conclusion. Rethink what shift means.

    The sign test is paired by foreground: `build_spectrum.py` puts the same subject and
    the same temporal window at every level, so comparing L1 with L5 within a foreground
    removes subject variance entirely. That pairing is why 24 clips per level is enough.

METRICS
    MAD, MSE and dtSSD come from RVM's own `evaluation/evaluate_hr.py`, imported rather
    than reimplemented, so the numbers are directly comparable to published RVM results.

    `pha_grad` is deliberately excluded: `MetricGRAD` calls `np.int` (removed in NumPy
    1.24) and `kornia.filters.filter2D` (renamed `filter2d` in Kornia 0.6), so it cannot
    run on a current environment without patching vendored code. MAD/MSE/dtSSD are
    sufficient for a monotonicity test. Grad and Conn for the paper's tables come from
    `evaluate_lr.py` instead (numpy, patched), through `score(..., extra=)` (2026-10-26).

USAGE
    python validate_spectrum.py --spectrum D:/.../tier_a_sd \
        --checkpoint ../rvm_mobilenetv3.pth --variant mobilenetv3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List

import torch

# The parent repo holds model/, inference.py and evaluation/.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model import MattingNetwork                                    # noqa: E402
from inference import convert_video                                 # noqa: E402
from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD  # noqa: E402

METRICS = ("mad", "mse", "dtssd")


def log(msg: str) -> None:
    """Print immediately; see grade_backgrounds.log for why the flush matters."""
    print(msg, flush=True)


def clip_dirs(subset_root: str) -> List[str]:
    """Return the clip directories, ignoring anything that is not a 4-digit clip id.

    The filter is not cosmetic: a stray directory here would be treated as a clip and the
    run would die looking for frames inside it. The 2026-09-23 relayout left four empty
    `bgr`/`com`/`fgr`/`pha` directories behind for exactly this reason.
    """
    return sorted(d for d in os.listdir(subset_root)
                  if d.isdigit() and os.path.isdir(os.path.join(subset_root, d)))


def predict(model, spectrum: str, subset: str, clip: str, pred_root: str,
            downsample_ratio, seq_chunk: int) -> str:
    """Run stock RVM over one clip's composites, writing a predicted alpha sequence."""
    out_dir = os.path.join(pred_root, subset, clip)
    alpha_dir = os.path.join(out_dir, "pha")
    if os.path.isdir(alpha_dir) and os.listdir(alpha_dir):
        return alpha_dir                       # resume: this clip is already done
    convert_video(
        model,
        input_source=os.path.join(spectrum, subset, clip, "com"),
        output_type="png_sequence",
        output_alpha=alpha_dir,
        downsample_ratio=downsample_ratio,
        seq_chunk=seq_chunk,
        progress=False,
    )
    return alpha_dir


def score(true_dir: str, pred_dir: str, mad, mse, dtssd, names=None, warmup: int = 0,
          per_frame: bool = False, extra=None) -> Dict[str, float]:
    """Per-clip means of MAD, MSE and dtSSD over one clip's frames.

    `names` restricts scoring to a subset of frames, which calibration uses so it can
    stage and predict 20 frames per clip instead of 100.

    `warmup` excludes the opening N frames from the reported means. RVM's recurrent state
    starts at zero, so early frames are systematically harder (clean MAD 3.23 over the
    first 20 frames against 3.01 over 100), and a test-time-trained layer is weakest there
    too because its fast weights have not accumulated. The two arms therefore have opposite
    time profiles over the same window. 10 matches MatAnyone's own `n_warmup`.

    `extra` maps further metric names to numpy callables f(pred, true) on [0, 1] float
    frames (Grad and Conn, tasks.md 2026-10-26); they share MAD's warmup.

    `per_frame` additionally returns the untruncated per-frame series under `_per_frame`.
    The adaptation curve is a result in its own right -- it answers how fast the inner loop
    helps, which a single mean cannot -- and the values are computed either way.
    """
    import cv2

    names = sorted(names) if names is not None else sorted(os.listdir(true_dir))

    # Truth and prediction frames are paired BY POSITION, not by filename. RVM's
    # ImageSequenceWriter names its output from an internal counter starting at zero
    # (inference_utils.py:83), so predictions are always 0000.png, 0001.png, ... whatever
    # the input frames were called. That happens to coincide with the source names when a
    # clip is processed from its first frame, which is why name-matching worked until
    # calibration started sampling a middle slice -- feeding frames 0035..0064 produced
    # predictions 0000..0029 and the lookup failed.
    pred_names = sorted(os.listdir(pred_dir))
    if len(pred_names) != len(names):
        raise RuntimeError(
            f"{len(names)} truth frames but {len(pred_names)} predictions in {pred_dir}. "
            f"Positional pairing needs equal counts; a partial inference run is the usual "
            f"cause (delete the prediction directory and re-run).")

    acc = {m: [] for m in METRICS + tuple(extra or ())}
    prev_p = prev_t = None
    for i, (name, pred_name) in enumerate(zip(names, pred_names)):
        t = cv2.imread(os.path.join(true_dir, name), cv2.IMREAD_GRAYSCALE)
        p = cv2.imread(os.path.join(pred_dir, pred_name), cv2.IMREAD_GRAYSCALE)
        t = torch.from_numpy(t).cuda().float().div_(255)
        p = torch.from_numpy(p).cuda().float().div_(255)
        acc["mad"].append(float(mad(p.clone(), t.clone())))
        acc["mse"].append(float(mse(p.clone(), t.clone())))
        if i > 0:
            acc["dtssd"].append(float(dtssd(p, prev_p, t, prev_t)))
        if extra:
            pn, tn = p.cpu().numpy(), t.cpu().numpy()
            for m, fn in extra.items():
                acc[m].append(float(fn(pn, tn)))
        prev_p, prev_t = p, t

    # dtSSD has no value for frame 0 (it needs a predecessor), so its series is one
    # shorter. Truncating by a fixed count would therefore drop a different frame for
    # dtSSD than for MAD; offsetting keeps the same frames excluded across all metrics.
    out = {}
    for m, v in acc.items():
        if not v:
            continue
        cut = warmup if m != "dtssd" else max(0, warmup - 1)
        kept = v[cut:] if cut < len(v) else v
        out[m] = float(sum(kept) / len(kept))
    if per_frame:
        out["_per_frame"] = {m: [round(x, 5) for x in v] for m, v in acc.items() if v}
    return out


def spearman(x: List[float], y: List[float]) -> float:
    """Spearman rank correlation. Implemented here to avoid a SciPy dependency."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):                  # average ties, as Spearman requires
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def sign_test(increases: int, n: int) -> float:
    """Two-sided exact binomial p under H0: an increase is a coin flip."""
    if n == 0:
        return 1.0
    k = max(increases, n - increases)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", required=True, help="root built by build_spectrum.py")
    ap.add_argument("--truth", default=None,
                    help="root holding ground-truth alpha, when it lives elsewhere. Needed "
                         "for capture-shift trees, which carry degraded composites only: "
                         "the matte is a property of the scene, so it is not duplicated per "
                         "severity. Resolved via each manifest entry's source_clip.")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3", choices=["mobilenetv3", "resnet50"])
    ap.add_argument("--pred-dir", default=None, help="defaults to <spectrum>_pred_arm1")
    ap.add_argument("--downsample-ratio", type=float, default=None,
                    help="None lets RVM auto-select (1.0 at 512x288)")
    ap.add_argument("--seq-chunk", type=int, default=12)
    ap.add_argument("--out", default="validation.json")
    args = ap.parse_args()

    with open(os.path.join(args.spectrum, "manifest.json"), encoding="utf-8") as fh:
        manifest = json.load(fh)
    subset = manifest["subset"]
    by_clip = {c["clip"]: c for c in manifest["clips"]}
    pred_root = args.pred_dir or (args.spectrum.rstrip("/\\") + "_pred_arm1")

    if not torch.cuda.is_available():
        log("[warn] no CUDA. The metric classes imported from evaluate_hr call .cuda(); "
            "this will fail.")

    log(f"[info] loading stock RVM ({args.variant}) from {args.checkpoint}")
    model = MattingNetwork(args.variant).eval().cuda()
    model.load_state_dict(torch.load(args.checkpoint))

    mad, mse, dtssd = MetricMAD(), MetricMSE(), MetricDTSSD()
    clips = clip_dirs(os.path.join(args.spectrum, subset))
    log(f"[info] {len(clips)} clips; predictions -> {pred_root}")

    rows = []
    for i, clip in enumerate(clips, 1):
        meta_i = by_clip.get(clip, {})
        truth_root = args.truth or args.spectrum
        truth_clip = meta_i.get("source_clip", clip) if args.truth else clip
        true_dir = os.path.join(truth_root, subset, truth_clip, "pha")
        with torch.no_grad():
            pred_dir = predict(model, args.spectrum, subset, clip, pred_root,
                               args.downsample_ratio, args.seq_chunk)
        m = score(true_dir, pred_dir, mad, mse, dtssd)
        meta = by_clip.get(clip, {})
        # `pair_key` identifies the thing held constant across levels. On a capture-shift
        # tree that is the SOURCE CLIP: one foreground on one background, appearing once
        # per severity. Pairing on `foreground_clip` there is wrong, because a foreground
        # recurs on several backgrounds -- on the 2026-09-25 run 24 source clips collapsed
        # into 10 foreground keys, silently discarding 14 pairs and keeping whichever clip
        # happened to be written last. On the background spectrum the two coincide, since
        # each foreground appears exactly once per level.
        rows.append({"clip": clip, "level": meta.get("level"),
                     "foreground": meta.get("foreground_clip"),
                     "pair_key": meta.get("source_clip") or meta.get("foreground_clip"),
                     "background_category": meta.get("background_category"), **m})
        log(f"  [{i:>3}/{len(clips)}] {clip}  L{meta.get('level')}  "
            f"MAD {m['mad']:7.3f}  MSE {m['mse']:7.3f}  dtSSD {m['dtssd']:7.3f}  "
            f"{meta.get('background_category')}")

    # ---- per level ------------------------------------------------------------------
    levels = sorted({r["level"] for r in rows if r["level"] is not None})
    per_level = {}
    for lv in levels:
        sub = [r for r in rows if r["level"] == lv]
        per_level[lv] = {}
        for m in METRICS:
            vals = [r[m] for r in sub]
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / max(1, len(vals) - 1)
            per_level[lv][m] = {"mean": round(mean, 4),
                                "sem": round(math.sqrt(var / len(vals)), 4),
                                "n": len(vals)}

    log("\n=== stock RVM by level ===")
    log(f"  {'level':<6}{'n':>4}  {'MAD':>16}{'MSE':>16}{'dtSSD':>16}")
    for lv in levels:
        p = per_level[lv]
        log(f"  L{lv:<5}{p['mad']['n']:>4}  "
            + "".join(f"{p[m]['mean']:>10.3f}+/-{p[m]['sem']:<5.3f}" for m in METRICS))

    # ---- the falsifier ---------------------------------------------------------------
    rho = spearman([r["level"] for r in rows], [r["mad"] for r in rows])

    paired = defaultdict(dict)
    for r in rows:
        paired[r["pair_key"]][r["level"]] = r["mad"]
    lo, hi = levels[0], levels[-1]
    pairs = [(v[lo], v[hi]) for v in paired.values() if lo in v and hi in v]
    increases = sum(1 for a, b in pairs if b > a)
    p_value = sign_test(increases, len(pairs))

    means = [per_level[lv]["mad"]["mean"] for lv in levels]
    inversions = sum(1 for a, b in zip(means, means[1:]) if b < a)

    if rho <= 0:
        verdict = ("REFUTED - error does not rise with the grading. The ordering ranks "
                   "something that does not affect matting.")
    elif p_value < 0.05 and inversions <= 1:
        verdict = "VALIDATED - the grading is a shift axis for stock RVM."
    else:
        verdict = (f"AMBIGUOUS - rho > 0 but sign-test p = {p_value:.4f} and "
                   f"{inversions} inversions.")

    log(f"\n=== falsifier ===")
    log(f"  Spearman rho (level vs MAD, n={len(rows)}): {rho:+.4f}")
    log(f"  paired L{lo} -> L{hi} by foreground: {increases}/{len(pairs)} increased, "
        f"sign-test p = {p_value:.4f}")
    log(f"  per-level mean MAD: {[round(m, 3) for m in means]}  ({inversions} inversions)")
    log(f"\n  VERDICT: {verdict}")

    # Per-category means answer the question the grading raised about Mountain, which the
    # 50/50 weighting placed in L1 on low clutter despite being an outdoor scene.
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["background_category"]].append(r["mad"])
    log("\n=== mean MAD by background category (ordered by level) ===")
    seen = []
    for lv in levels:
        for r in sorted([x for x in rows if x["level"] == lv],
                        key=lambda x: x["background_category"] or ""):
            cat = r["background_category"]
            if cat and cat not in seen:
                seen.append(cat)
                vals = by_cat[cat]
                log(f"  L{lv}  {cat:<14} {sum(vals) / len(vals):7.3f}  (n={len(vals)})")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"spectrum": os.path.abspath(args.spectrum),
                   "checkpoint": args.checkpoint, "variant": args.variant,
                   "metrics_note": "MAD/MSE/dtSSD from RVM evaluate_hr; pha_grad excluded "
                                   "(np.int and kornia.filter2D are both removed APIs)",
                   "per_level": per_level, "spearman_rho": round(rho, 4),
                   "paired_increases": increases, "paired_n": len(pairs),
                   "sign_test_p": round(p_value, 6), "inversions": inversions,
                   "verdict": verdict,
                   "by_category": {k: round(sum(v) / len(v), 4) for k, v in by_cat.items()},
                   "clips": rows}, fh, indent=2)
    log(f"\n[ok] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
