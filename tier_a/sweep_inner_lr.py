"""Stage 1: find `inner_lr`, and measure what the TTT layer costs.

WHY THIS RUNS BEFORE ANY ARM
    `ttt_convgru.py` computes its inner loss with `F.mse_loss` at the default
    `reduction='mean'`. At decode4/HD that divides by N = 1 x 64 x 17 x 30 = 32,640, so
    **`inner_lr=1.0` in this code equals a sum-reduction learning rate of 3.06e-05.** ViT3's
    reported "~1.0" is under an unstated convention, so it cannot be adopted -- the two
    numbers share a name and nothing else.

    The consequence is not cosmetic. If arm 2 runs at an untuned LR and shows no gain, the
    result cannot distinguish "test-time training does not help matting" from "the inner
    loop was effectively switched off". Arm 2 is the paper's claim, and arm 6's sabotage
    controls only mean something if arm 2 was adapting in the first place.

PRE-REGISTERED PROTOCOL (settled 2026-09-25, before any number existed)
    1. Range: decades {1, 10, 100, 1e3, 1e4}. The sum-reduction equivalence above puts the
       plausible ViT3-equivalent region at 1e3-1e4. Extend only if the optimum sits at an
       endpoint.
    2. Selection metric: **MAD and dtSSD. Never the inner reconstruction loss.** arXiv
       2602.21204 reports that more inner steps lower the fitting loss while degrading
       downstream quality, so the two objectives actively disagree; selecting on the inner
       loss would optimise the wrong thing.
    3. Pilot: **stratified across background bands and disjoint from the 24 evaluation
       clips.** The severity calibration's pilot was neither -- it took the first six clips,
       all from band L1 -- which is exactly why its targets did not transfer.
    4. One global value, tuned at a single condition and severity, then held fixed across
       every level and condition. Per-condition or per-level tuning would fit the axis.

WHAT ELSE THIS PRODUCES
    Stock RVM and `inner_lr=0` run as reference points in the same sweep, so the table
    shows directly whether any LR beats the frozen baseline. It also times each
    configuration, which gives the **FPS and peak-memory cost of the TTT layer** that
    `TRACK_A_RQ3_substrate.md` asks for before any training, and `max|dW|` per frame as a
    direct check that adaptation is happening at all rather than being inferred from
    quality.

USAGE
    python sweep_inner_lr.py --spectrum D:/.../tier_a_sd --out sweep_inner_lr.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Dict, List

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from model import MattingNetwork                                       # noqa: E402
from inference import convert_video                                    # noqa: E402
from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD   # noqa: E402
from rvm_ttt.ttt_convgru import graft                                  # noqa: E402
from rvm_ttt.ttt_inplace import resolve_loss_kind                      # noqa: E402

from apply_capture_shift import write_degraded_clip                    # noqa: E402
from validate_spectrum import log, score                               # noqa: E402

# Revised 2026-09-26: both sweeps put the optimum at or below 1.0 and diverged
# (max|dW| NaN) at 10, trained weights included. The grid now runs downward.
LR_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]


def pick_pilot(spectrum: str, subset: str, exclude: set, n: int) -> List[str]:
    """Stratified pilot clips, disjoint from `exclude`.

    Stratification is the correction to ADDENDUM 26: the severity calibration drew its
    pilot from the front of the clip list, which is entirely background band L1 and
    materially harder than average, and its severities consequently did not transfer to
    the evaluation set. Here the pool is grouped by band and sampled round-robin.
    """
    with open(os.path.join(spectrum, "manifest.json"), encoding="utf-8") as fh:
        clips = json.load(fh)["clips"]
    by_band: Dict[int, List[str]] = {}
    for c in clips:
        if c["clip"] not in exclude:
            by_band.setdefault(c["level"], []).append(c["clip"])
    picked, i = [], 0
    while len(picked) < n and any(by_band.values()):
        for band in sorted(by_band):
            if by_band[band] and len(picked) < n:
                picked.append(by_band[band].pop(i % max(1, len(by_band[band]))))
        i += 1
    bands = {}
    for c in picked:
        b = next(x["level"] for x in clips if x["clip"] == c)
        bands[b] = bands.get(b, 0) + 1
    log(f"[pilot] {len(picked)} clips, band spread {dict(sorted(bands.items()))}, "
        f"disjoint from {len(exclude)} evaluation clips")
    return picked


def stage_degraded(spectrum: str, subset: str, clips: List[str], condition: str, param,
                   dest: str, seed: int) -> None:
    """Write the pilot's composites once; every LR reuses them.

    `param=None` copies the clean frames instead of degrading them, which is how the
    severity-0 reference is staged.
    """
    for clip in clips:
        dst = os.path.join(dest, subset, clip, "com")
        if os.path.isdir(dst) and len(os.listdir(dst)):
            continue
        src = os.path.join(spectrum, subset, clip, "com")
        if param is None:
            os.makedirs(dst, exist_ok=True)
            for n in sorted(os.listdir(src)):
                shutil.copyfile(os.path.join(src, n), os.path.join(dst, n))
        else:
            write_degraded_clip(src, dst, condition, param, seed)
    log(f"[stage] pilot at {condition}={param if param is not None else 'CLEAN'} -> {dest}")


class DeltaRecorder:
    """Record max|dW| per frame from a grafted TTTConvGRU.

    Quality metrics alone cannot distinguish "the LR is wrong" from "adaptation does
    nothing", so the magnitude of the fast-weight update is measured directly rather than
    inferred. A layer whose weights barely move is not being tested.
    """

    def __init__(self, module):
        self.module = module
        self.deltas: List[float] = []
        self.drifts: List[float] = []   # max over the batch of ||(w-w0, b-b0)|| / ||w0||
        target = getattr(module, "stepper", module)   # option (C): the head steps via its GRU
        self._orig = target.forward_single_frame
        target.forward_single_frame = self._wrapped

    def _wrapped(self, x, state):
        if hasattr(self.module, "state_stats"):          # option (C), ttt_inplace.py
            out, new_state = self._orig(x, state)
            d, drift = self.module.state_stats(state, new_state)
            if d is not None:
                self.deltas.append(d)
            self.drifts.append(drift)
            return out, new_state
        before = None if state is None else state[0]
        out, new_state = self._orig(x, state)
        if before is not None:
            self.deltas.append(float((new_state[0] - before).abs().max()))
        w, b, m = new_state[0], new_state[1], self.module
        d = ((w - m.w0).double().pow(2).flatten(1).sum(1)
             + (b - m.b0).double().pow(2).flatten(1).sum(1)).sqrt() / m.w0.double().norm()
        self.drifts.append(float(d.max()))
        return out, new_state

    def summary(self) -> Dict[str, float]:
        if not self.deltas:
            return {"max_dW_mean": 0.0, "max_dW_last": 0.0, "n": 0}
        g = self.module.guard_report()
        return {"max_dW_mean": float(np.mean(self.deltas)),
                "max_dW_last": float(self.deltas[-1]),
                "n": len(self.deltas), "max_drift": float(np.max(self.drifts)),
                "guard_clipped": g["clipped"], "guard_skipped": g["skipped"]}


def run_config(name: str, ttt_kwargs, args, subset, clips, in_root, metrics,
               truth_names=None) -> Dict:
    """Load a fresh model, optionally graft, run the pilot, and score it.

    `truth_names` scores against a subset of each clip's ground-truth frames, for inputs
    that start mid-clip (`restart_probe.py`). `score()` pairs by position, so it must list
    exactly the frames that were fed in. None scores the whole clip, as the sweep does.

    The model is reloaded per configuration because `graft` replaces RVM's ConvGRU in
    place and the original is not recoverable.
    """
    model = MattingNetwork(args.variant).eval().cuda()
    model.load_state_dict(torch.load(args.checkpoint))
    rec = None
    if ttt_kwargs is not None:
        module = graft(model, args.graft_point, **ttt_kwargs)
        if args.ttt_checkpoint:
            # `inner_lr` is a plain float attribute, not a buffer, so it is NOT in the
            # state dict. Grafting at the swept LR and then loading the trained weights
            # gives the trained projections running at that test-time LR, which is exactly
            # what a sensitivity sweep needs.
            blob = torch.load(args.ttt_checkpoint)
            module.load_state_dict(blob["ttt_state_dict"])
        rec = DeltaRecorder(module)

    mad, mse, dtssd = metrics
    pred_root = os.path.join(args.work, f"pred_{name}")
    shutil.rmtree(pred_root, ignore_errors=True)

    rows, frames, t0 = [], 0, time.time()
    for clip in clips:
        src = os.path.join(in_root, subset, clip, "com")
        out_dir = os.path.join(pred_root, subset, clip, "pha")
        with torch.no_grad():
            convert_video(model, input_source=src, output_type="png_sequence",
                          output_alpha=out_dir, downsample_ratio=args.downsample_ratio,
                          seq_chunk=args.seq_chunk, progress=False)
        frames += len(os.listdir(out_dir))
        m = score(os.path.join(args.spectrum, subset, clip, "pha"), out_dir,
                  mad, mse, dtssd, names=truth_names, warmup=args.warmup, per_frame=True)
        rows.append({"clip": clip, "mad": m["mad"], "dtssd": m["dtssd"],
                     "per_frame_mad": m["_per_frame"]["mad"]})
    elapsed = time.time() - t0

    res = {"config": name,
           "mad": float(np.mean([r["mad"] for r in rows])),
           "dtssd": float(np.mean([r["dtssd"] for r in rows])),
           "fps": frames / elapsed if elapsed else 0.0,
           "peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
           "clips": rows}
    if rec is not None:
        res.update(rec.summary())
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", required=True, help="the clean spectrum (ground truth)")
    ap.add_argument("--levels", default="capture_levels.json")
    ap.add_argument("--condition", default="blur",
                    help="one condition only; the LR is global and must not be tuned per "
                         "condition")
    ap.add_argument("--also-clean", action="store_true", default=True,
                    help="also measure every config at severity 0. Without it a bad number "
                         "cannot be attributed: the 2026-09-26 sweep measured only at blur "
                         "rung 3 and could not separate 'the layer hurts on this data' from "
                         "'the layer hurts under blur'.")
    ap.add_argument("--severity", type=int, default=3,
                    help="1-based severity rung to tune at. 3 gives clear degradation "
                         "(~+25% on blur) without saturating.")
    ap.add_argument("--pilot-clips", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--graft-point", default="decode4")
    ap.add_argument("--ttt-checkpoint", default=None,
                    help="trained layer from train_ttt.py, e.g. "
                         "ttt_checkpoints/ttt_step20000.pth. WITHOUT this the sweep grafts "
                         "an UNTRAINED module and re-measures the +127% result from "
                         "2026-09-25, which tells you nothing about the trained layer.")
    ap.add_argument("--checkpoint", default=os.path.join(REPO, "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--downsample-ratio", type=float, default=None)
    ap.add_argument("--seq-chunk", type=int, default=1,
                    help="1, not 12: the inner loop is sequential per frame, and a larger "
                         "chunk would change what the fast weights see between updates")
    ap.add_argument("--work", default=None)
    ap.add_argument("--lr-grid", default=None,
                    help=f"comma-separated inner LRs; default {LR_GRID} (C2: tasks.md 2026-10-20)")
    ap.add_argument("--inner-loss", default=None, choices=["mse", "corr"],
                    help="*_inplace only; default: the checkpoint's own, else mse")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sweep_inner_lr.json")
    args = ap.parse_args()
    args.work = args.work or (args.spectrum.rstrip("/\\") + "_lrsweep")
    grid = [float(x) for x in args.lr_grid.split(",")] if args.lr_grid else list(LR_GRID)
    blob = torch.load(args.ttt_checkpoint) if args.ttt_checkpoint else None
    args.loss_kind = resolve_loss_kind(blob, args.inner_loss)
    if args.loss_kind != "mse" and not args.graft_point.endswith("_inplace"):
        raise SystemExit("--inner-loss corr needs an *_inplace graft point")
    lk = {"loss_kind": args.loss_kind} if args.loss_kind != "mse" else {}

    with open(args.levels, encoding="utf-8") as fh:
        cal = json.load(fh)
    spec = cal["conditions"][args.condition]
    rung = spec["levels"][args.severity - 1]
    param = rung["param"]
    log(f"[info] tuning on {args.condition}={param} "
        f"(calibrated {rung['achieved']:+.1%} on its pilot)")

    with open(os.path.join(args.spectrum, "manifest.json"), encoding="utf-8") as fh:
        subset = json.load(fh)["subset"]

    # Everything the severity work touched is off-limits: its own pilot AND the 24
    # evaluation clips. Tuning on either would be fitting to footage the arms are scored on.
    used = set(cal.get("pilot_clips", []))
    pool = cal["eval_clips"]
    step = len(pool) / 24
    used |= {pool[int(i * step)] for i in range(24)}
    clips = pick_pilot(args.spectrum, subset, used, args.pilot_clips)

    roots = {"blur": os.path.join(args.work, "in_degraded")}
    stage_degraded(args.spectrum, subset, clips, args.condition, param,
                   roots["blur"], args.seed)
    if args.also_clean:
        roots["clean"] = os.path.join(args.work, "in_clean")
        stage_degraded(args.spectrum, subset, clips, args.condition, None,
                       roots["clean"], args.seed)

    metrics = (MetricMAD(), MetricMSE(), MetricDTSSD())
    if not args.ttt_checkpoint:
        log("[warn] no --ttt-checkpoint: this will sweep an UNTRAINED layer. The 2026-09-25 "
            "run showed that costs +127% before adaptation is switched on, so the numbers "
            "will describe random projections rather than the trained layer.")
    else:
        log(f"[info] trained layer: {args.ttt_checkpoint}")

    # `capacity_lr0` is the control that matters now: the TRAINED layer with adaptation
    # switched off. It separates what the added parameters buy from what the inner loop
    # buys. Against stock it measures capacity; arm 2 against IT measures adaptation.
    configs = [("stock", None), ("capacity_lr0", dict(inner_lr=0.0, **lk))]
    configs += [(f"lr_{lr:g}", dict(inner_lr=lr, **lk)) for lr in grid]

    results = []
    for name, kw in configs:
        log(f"\n[run] {name}")
        torch.cuda.reset_peak_memory_stats()
        r = run_config(name, kw, args, subset, clips, roots["blur"], metrics)
        if "clean" in roots:
            # Severity 0 on the SAME clips and configs. Without it a bad degraded number
            # cannot be attributed: "the layer hurts on this data" and "the layer hurts
            # under blur" are different claims, and the 2026-09-26 sweep could not tell
            # them apart. This is the arm-5 comparison in miniature.
            c = run_config(name + "_clean", kw, args, subset, clips, roots["clean"], metrics)
            r["mad_clean"] = c["mad"]
            r["dtssd_clean"] = c["dtssd"]
            for k in ("max_drift", "guard_clipped", "guard_skipped"):
                if k in c:
                    r[k + "_clean"] = c[k]
        results.append(r)
        log(f"      MAD {r['mad']:.4f}"
            + (f"  clean {r['mad_clean']:.4f}" if "mad_clean" in r else "")
            + f"  dtSSD {r['dtssd']:.4f}  {r['fps']:.1f} fps"
            + (f"  max|dW| {r['max_dW_mean']:.3e}" if "max_dW_mean" in r else "")
            + (f"  drift {r['max_drift']:.3e}  guard clip {r['guard_clipped']} skip "
               f"{r['guard_skipped']}" if "max_drift" in r else ""))

    stock = next(r for r in results if r["config"] == "stock")
    log(f"\n=== sweep, relative to stock RVM (MAD {stock['mad']:.4f}, "
        f"{stock['fps']:.1f} fps) ===")
    log(f"  {'config':<14}{'MAD blur':>10}{'vs stock':>10}{'MAD clean':>11}{'vs stock':>10}"
        f"{'SHIFT GAIN':>12}")
    for r in results:
        d = 100 * (r["mad"] / stock["mad"] - 1)
        if "mad_clean" in r and "mad_clean" in stock:
            dc = 100 * (r["mad_clean"] / stock["mad_clean"] - 1)
            # The differential RQ3 actually claims: how much more the layer helps under
            # shift than it does with none. Uniform gain => capacity, not adaptation.
            log(f"  {r['config']:<14}{r['mad']:>10.4f}{d:>+9.1f}%{r['mad_clean']:>11.4f}"
                f"{dc:>+9.1f}%{d - dc:>+11.1f} pp")
        else:
            log(f"  {r['config']:<14}{r['mad']:>10.4f}{d:>+9.1f}%")

    swept = [r for r in results if r["config"].startswith("lr_")]
    best = min(swept, key=lambda r: r["mad"])
    at_edge = best["config"] in (f"lr_{grid[0]:g}", f"lr_{grid[-1]:g}")
    beats_stock = best["mad"] < stock["mad"]
    log(f"\n  best swept LR: {best['config']} (MAD {best['mad']:.4f}, "
        f"{100 * (best['mad'] / stock['mad'] - 1):+.1f}% vs stock)")
    if at_edge:
        log("  WARNING: the optimum is at a grid endpoint. Per the pre-registered "
            "protocol, extend the range and re-run before adopting it.")
    if not beats_stock:
        log("  NOTE: no LR beat stock RVM on this condition. That is a real result, not a "
            "tuning failure -- but check max|dW| first: if the fast weights barely moved "
            "at every LR, the layer was never adapting and the range is wrong.")

    # Outputs that differ only in checkpoint must be distinguishable from their content.
    provenance = None
    if args.ttt_checkpoint:
        with open(args.ttt_checkpoint, "rb") as fh:
            provenance = {"path": os.path.abspath(args.ttt_checkpoint),
                          "sha256": hashlib.sha256(fh.read()).hexdigest()}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"condition": args.condition, "param": param,
                   "severity_rung": args.severity, "warmup": args.warmup,
                   "pilot_clips": clips, "lr_grid": grid, "inner_loss": args.loss_kind,
                   "selection_metric": "MAD (mean over frames >= warmup), never the inner "
                                       "reconstruction loss",
                   "best": best["config"], "optimum_at_grid_edge": at_edge,
                   "beats_stock": beats_stock, "ttt_checkpoint": provenance,
                   "results": results}, fh, indent=2)
    log(f"\n[ok] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
