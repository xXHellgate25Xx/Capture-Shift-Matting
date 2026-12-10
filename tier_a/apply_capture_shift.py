"""Build RQ3's graded axis from capture-condition shift, with calibrated severities.

WHY THIS REPLACES THE BACKGROUND AXIS
    `validate_spectrum.py` refuted grading by background composition: stock RVM's error did
    not rise along it (rho = -0.128), and the variance decomposition showed why -- level
    explained 2.9% of MAD, background category 10.2%, foreground identity ~90%. No
    parameterisation of background composition could carry a graded claim.

    Severity of a capture degradation is a *physical* parameter. It is monotone in the
    input by construction, independent of the model, and can be pushed until degradation is
    unambiguous. None of those were true of a learned distance over background statistics.

WHAT IS STILL NOT GUARANTEED
    Monotone input does not imply monotone error. RVM may be robust at low severity and
    saturate at high. **`validate_spectrum.py` runs on this axis too, before any arm**, and
    a REFUTED verdict here would be as informative as the last one.

CALIBRATED SEVERITIES, AND WHY THAT IS NOT CIRCULAR
    Round parameter values risk repeating the background axis's failure in a new costume:
    four levels across which nothing much happens. So severities are chosen to hit target
    degradations of stock RVM (default 10/20/30/40% above clean MAD).

    This is spacing, not ordering. The axis is sigma (or blur length, or JPEG quality),
    which exists and is monotone regardless of any measurement. Calibration only decides
    where to sample along it. That is a different thing from deriving the *ordering* from
    baseline error, which would be circular.

    It nonetheless uses arm-1 measurements, so **calibration runs on a pilot subset of
    clips that is disjoint from the evaluation clips** (`--pilot-clips`, taken from the
    front of the list; evaluation uses the remainder). Nothing is calibrated and evaluated
    on the same footage.

THE PAIRING GETS TIGHTER
    A severity ladder holds the foreground *and* the background fixed, varying only the
    degradation. Both the ~90% subject variance and the ~10% background variance are
    controlled, which the background axis could never do. Severity 0 is the clean clip and
    is therefore arm 5's in-distribution control, obtained for free.

USAGE
    python apply_capture_shift.py --mode calibrate --spectrum D:/.../tier_a_sd
    python apply_capture_shift.py --mode apply     --spectrum D:/.../tier_a_sd \
        --out D:/.../tier_a_capture
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
from typing import Dict, List

import numpy as np
from PIL import Image

from validate_spectrum import clip_dirs, log, predict, score          # noqa: F401

# Coarse grids searched during calibration. Ordered from mild to severe so the achieved
# degradation is monotone in index, which is what makes target-matching a simple scan.
GRIDS = {
    # Revised after the 2026-09-24 pilot. The original grids started far too severe for
    # blur and JPEG: L=3 already cost 23.6% and q=85 already cost 53.2%, so three of four
    # targets collapsed onto one parameter in each. Stock RVM's sensitivity ranking turned
    # out to be blur > JPEG >> noise, which is itself a result worth reporting.
    "noise": [1, 2, 3, 4, 5, 6, 8, 12, 16],         # Gaussian sigma, 0-255 units
    "blur": [1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 4.0],   # fractional pixels; see _blur_kernel
    "jpeg": [99, 96, 93, 90, 86, 82, 78, 74, 70, 66],   # quality at 4:4:4; see _jpeg
    # PLAN S3.3 (tasks.md 2026-12-03/04): libx264 CRF, a whole clip at a time; see
    # capture_codec.py. Calibrate it on its own: --conditions h264 --levels <own file>.
    # At 4:2:0, CRF 18 already cost +42% on the pilot, so h264 is calibrated at 4:4:4 and
    # h264_420 reuses its CRFs at 4:2:0 (as jpeg420 reuses jpeg's qualities).
    "h264": [2, 6, 10, 14, 18, 22, 26, 30, 36],
}
H264_PIX = {"h264": "yuv444p", "h264_420": "yuv420p"}
DEFAULT_TARGETS = [0.10, 0.20, 0.30, 0.40]


def _gauss_noise(a: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Per-frame sensor noise. Drawn fresh each frame, as a real sensor would."""
    return np.clip(a + rng.normal(0.0, sigma, a.shape), 0.0, 255.0)


def _blur_kernel(length: float) -> np.ndarray:
    """Antialiased horizontal box kernel of FRACTIONAL width `length` pixels.

    Fractional width is not a refinement, it is required. The 2026-09-24 calibration found
    that an integer box of length 3 -- the mildest possible non-identity kernel -- already
    degrades stock RVM by 23.6%, overshooting three of the four targets, so all four levels
    collapsed onto the same parameter. A ladder needs sub-3 exposure smears, which is also
    the physically ordinary case: real motion blur is not quantised to whole pixels.

    Each tap's weight is the overlap between the pixel it covers and the box, so
    length=3 gives [1, 1, 1] and length=1.5 gives [0.25, 1, 0.25].
    """
    half = length / 2.0
    reach = int(np.ceil(half - 0.5))
    taps = np.arange(-reach, reach + 1, dtype=np.float64)
    w = np.clip(np.minimum(taps + 0.5, half) - np.maximum(taps - 0.5, -half), 0.0, None)
    return w / w.sum()


def _motion_blur(a: np.ndarray, length: float) -> np.ndarray:
    """Horizontal motion blur of fractional `length` pixels.

    Direction is fixed rather than random so that severity is the only thing varying along
    the ladder; a varying angle would confound the axis with blur direction.
    """
    if length <= 1.0:
        return a
    w = _blur_kernel(float(length))
    reach = len(w) // 2
    p = np.pad(a, ((0, 0), (reach, reach), (0, 0)), mode="edge")
    out = np.zeros_like(a, dtype=np.float64)
    for i, weight in enumerate(w):
        if weight:
            out += weight * p[:, i:i + a.shape[1], :]
    return out


#: 4:4:4. Chroma subsampling is disabled ON PURPOSE -- see _jpeg.
JPEG_SUBSAMPLING = 0


def _jpeg(a: np.ndarray, quality: int, subsampling: int = JPEG_SUBSAMPLING) -> np.ndarray:
    """Round-trip through JPEG at the given quality, with chroma subsampling OFF.

    PIL defaults to 4:2:0 at every quality, including 99. Measured on a real composite,
    the damage that costs is concentrated exactly where matting is judged -- mean absolute
    error in the soft-alpha band at q=99 is **0.751 at 4:4:4 against 3.852 at 4:2:0, 5.1x
    worse** -- because halving chroma resolution destroys the colour differences that
    separate hair from background.

    That made JPEG ungradable: the subsampling hit is a step, not a knob, so every rung of
    the ladder carried it and the mildest grid point already cost 53.2% degradation. With
    4:4:4 the quantisation quality becomes the single continuous knob and the soft-edge
    error runs 0.751 -> 4.254 across q = 99..85, which is a usable range.

    The trade is that 4:2:0 is more typical of delivered video. This condition therefore
    measures *JPEG quantisation*, and should be described that way rather than as "JPEG".
    The subsampling result is worth reporting on its own: it alone costs several times what
    high-quality quantisation does.

    `subsampling=2` (4:2:0) is the `jpeg420` condition of PLAN O (tasks.md 2026-11-23): the
    same qualities as `jpeg`, so the difference between the two ladders is subsampling alone.
    """
    buf = io.BytesIO()
    Image.fromarray(a.astype(np.uint8)).save(buf, "JPEG", quality=int(quality),
                                             subsampling=subsampling)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.float32)


def degrade(a: np.ndarray, condition: str, param, rng: np.random.Generator) -> np.ndarray:
    """Apply one capture degradation to a float32 RGB frame in 0-255."""
    if condition == "noise":
        return _gauss_noise(a, float(param), rng)
    if condition == "blur":
        # float(), not int(): the grid is fractional and int() would collapse
        # 1.2/1.4/1.6/1.8 to 1 (identity) and 2.5 to 2, undoing the fractional kernel.
        return _motion_blur(a, float(param))
    if condition == "jpeg":
        return _jpeg(a, int(param))
    if condition == "jpeg420":
        return _jpeg(a, int(param), subsampling=2)
    raise ValueError(f"unknown condition {condition!r}")


def write_degraded_clip(src_com: str, dst_com: str, condition: str, param,
                        seed: int, names=None) -> None:
    """Write one clip's degraded composites. Only `com` changes; truth is untouched.

    `names` limits the write to a subset of frames; calibration uses it to work on 20
    frames per clip rather than 100.
    """
    os.makedirs(dst_com, exist_ok=True)
    if condition in H264_PIX:                # inter-frame codec: the clip is one sequence
        from capture_codec import h264_roundtrip
        h264_roundtrip(src_com, dst_com, int(param), names=names, pix_fmt=H264_PIX[condition])
        return
    rng = np.random.default_rng(seed)
    for name in (sorted(names) if names is not None else sorted(os.listdir(src_com))):
        with Image.open(os.path.join(src_com, name)) as im:
            a = np.asarray(im.convert("RGB"), dtype=np.float32)
        out = degrade(a, condition, param, rng)
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(
            os.path.join(dst_com, name))


def _mean_mad(model, spectrum, subset, clips, work, condition, param, seed, metrics,
              downsample_ratio, seq_chunk, n_frames, label="") -> float:
    """Mean arm-1 MAD over `clips` at one grid point. Used only during calibration.

    Works on the first `n_frames` frames of each clip, not the whole clip. Calibration only
    has to place four rungs, and a mean over 6 clips x 20 frames is ample for that; the
    full-length measurement happens later in `validate_spectrum.py`. At 100 frames this
    function alone accounted for ~44,000 PNG round-trips across a calibration run, which
    is what made the 2026-09-24 run look frozen.
    """
    import time

    import torch

    mad, mse, dtssd = metrics
    vals = []
    t0 = time.time()
    for i, clip in enumerate(clips, 1):
        src = os.path.join(spectrum, subset, clip, "com")
        # A MIDDLE slice, not a prefix. RVM's recurrent state starts at zero, so the
        # opening frames are systematically harder and respond differently to degradation:
        # measured on the same clips with only the subset changed, clean MAD was 3.2299
        # over the first 20 frames against 3.0088 over all 100, and noise at sigma=6 cost
        # +65% against +32%. A prefix calibrates on warm-up, not on steady state.
        all_names = sorted(os.listdir(src))
        start = max(0, (len(all_names) - n_frames) // 2)
        names = all_names[start:start + n_frames]
        dst_clip = os.path.join(work, "in", subset, clip)
        dst_com = os.path.join(dst_clip, "com")
        shutil.rmtree(dst_clip, ignore_errors=True)
        if param is None:
            os.makedirs(dst_com, exist_ok=True)
            for n in names:
                shutil.copyfile(os.path.join(src, n), os.path.join(dst_com, n))
        else:
            write_degraded_clip(src, dst_com, condition, param, seed, names=names)

        pred_root = os.path.join(work, "pred")
        shutil.rmtree(os.path.join(pred_root, subset, clip), ignore_errors=True)
        with torch.no_grad():
            pred_dir = predict(model, os.path.join(work, "in"), subset, clip, pred_root,
                               downsample_ratio, seq_chunk)
        m = score(os.path.join(spectrum, subset, clip, "pha"), pred_dir, mad, mse, dtssd,
                  names=names)
        vals.append(m["mad"])
        # Per-clip, because the alternative is a multi-minute silence that is
        # indistinguishable from a hang -- which is exactly how this presented.
        log(f"          {label}clip {i}/{len(clips)}  MAD {m['mad']:6.3f}  "
            f"{time.time() - t0:5.1f}s")
    return float(np.mean(vals))


def _interp_param(curve: List[dict], target: float, integer: bool = False):
    """Linearly interpolate the parameter that hits `target` degradation.

    The grid is swept mild-to-severe, so degradation is increasing along it and the two
    bracketing points can be found by a scan. Parameters themselves may increase (sigma,
    blur length) or decrease (JPEG quality); interpolating the parameter rather than
    assuming a direction handles both.

    Outside the grid the nearest endpoint is returned, which is what makes two rungs come
    out identical when the grid does not reach a target -- the caller warns on that rather
    than silently extrapolating into a region nothing was measured in.
    """
    pts = [(c["rel_degradation"], c["param"]) for c in curve]
    out = pts[0][1] if target <= pts[0][0] else pts[-1][1]
    for (d0, p0), (d1, p1) in zip(pts, pts[1:]):
        if d0 <= target <= d1 and d1 > d0:
            out = p0 + (target - d0) / (d1 - d0) * (p1 - p0)
            break
    return int(round(out)) if integer else round(float(out), 2)


def calibrate(args) -> Dict:
    """Find, per condition, the parameters hitting each target degradation.

    Runs on the pilot clips only. The achieved degradation is reported next to the target
    so the gap is visible rather than assumed -- a coarse grid will not hit 20.0% exactly,
    and a level that lands at 14% should be read as 14%.
    """
    import torch
    from model import MattingNetwork
    from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD

    with open(os.path.join(args.spectrum, "manifest.json"), encoding="utf-8") as fh:
        subset = json.load(fh)["subset"]
    all_clips = clip_dirs(os.path.join(args.spectrum, subset))
    pilot = all_clips[:args.pilot_clips]
    log(f"[calib] pilot = {len(pilot)} clips, disjoint from the "
        f"{len(all_clips) - len(pilot)} evaluation clips")

    model = MattingNetwork(args.variant).eval().cuda()
    model.load_state_dict(torch.load(args.checkpoint))
    metrics = (MetricMAD(), MetricMSE(), MetricDTSSD())
    work = os.path.join(args.spectrum + "_calib_work")
    shutil.rmtree(work, ignore_errors=True)

    clean = _mean_mad(model, args.spectrum, subset, pilot, work, None, None, args.seed,
                      metrics, args.downsample_ratio, args.seq_chunk, args.pilot_frames,
                      label="clean  ")
    log(f"[calib] clean arm-1 MAD on pilot: {clean:.4f}")

    targets = [float(t) for t in args.targets.split(",")]
    levels = {}
    for condition, grid in GRIDS.items():
        if condition not in args.conditions.split(","):
            continue
        log(f"\n[calib] {condition}: sweeping {grid}")
        curve = []
        for p in grid:
            m = _mean_mad(model, args.spectrum, subset, pilot, work, condition, p,
                          args.seed, metrics, args.downsample_ratio, args.seq_chunk,
                          args.pilot_frames, label=f"{condition}={p}  ")
            rel = (m - clean) / clean
            curve.append({"param": p, "mad": round(m, 4), "rel_degradation": round(rel, 4)})
            log(f"        {condition}={p:<4} MAD {m:7.4f}  {100 * rel:+6.1f}%")

        # Does the grid actually bracket the targets? If its mildest point already
        # overshoots, every target below that lands on the same parameter and the "ladder"
        # is one rung repeated -- which is exactly what happened to blur and JPEG on the
        # first pilot. Say so loudly rather than emitting duplicate levels quietly.
        mildest, harshest = curve[0]["rel_degradation"], curve[-1]["rel_degradation"]
        if mildest > min(targets):
            log(f"        WARNING: mildest grid point ({condition}={curve[0]['param']}) "
                f"already degrades {mildest:+.1%}, above the {min(targets):.0%} target. "
                f"Extend GRIDS['{condition}'] toward milder values and re-calibrate.")
        if harshest < max(targets):
            log(f"        WARNING: harshest grid point only reaches {harshest:+.1%}, "
                f"below the {max(targets):.0%} target. Extend the grid the other way.")

        # Interpolate the parameter, do not snap to the nearest grid point. Snapping made
        # the 2026-09-24 ladders uneven -- noise rungs landed at 12.0/16.4/32.0/44.1% and
        # blur at 9.4/20.9/23.6/48.7%, with adjacent rungs only 2.7 pp apart -- because a
        # grid fine enough to hit four targets by snapping is a grid that costs four times
        # as much to sweep. The curves are smooth and monotone, so interpolating between
        # bracketing points places the rungs properly from a coarse sweep.
        chosen = []
        for t in targets:
            p = _interp_param(curve, t, integer=(condition in ("jpeg", "h264")))
            chosen.append({"target": t, "param": p})

        seen = set()
        for c in chosen:
            if c["param"] in seen:
                log(f"        WARNING target {c['target']:.0%} duplicates param "
                    f"{c['param']} - the grid does not reach it; extend GRIDS "
                    f"['{condition}']")
            seen.add(c["param"])

        # Verify: the interpolated parameters are predictions, so measure them. Without
        # this the reported degradations would be estimates presented as results.
        log(f"        verifying {len(chosen)} interpolated rungs")
        for c in chosen:
            m = _mean_mad(model, args.spectrum, subset, pilot, work, condition,
                          c["param"], args.seed, metrics, args.downsample_ratio,
                          args.seq_chunk, args.pilot_frames,
                          label=f"verify {condition}={c['param']}  ")
            c["achieved"] = round((m - clean) / clean, 4)
            c["mad"] = round(m, 4)

        levels[condition] = {"grid_curve": curve, "levels": chosen}
        log(f"        chosen: " + ", ".join(
            f"{c['target']:.0%}->{c['param']} (measured {c['achieved']:+.1%})"
            for c in chosen))
        if condition == "h264":   # the 4:2:0 twin, not recalibrated; CRF 0 = subsampling only
            twin = {}
            for crf in [0] + [c["param"] for c in chosen]:
                m = _mean_mad(model, args.spectrum, subset, pilot, work, "h264_420", crf,
                              args.seed, metrics, args.downsample_ratio, args.seq_chunk,
                              args.pilot_frames, label=f"h264_420={crf}  ")
                twin[str(crf)] = {"mad": round(m, 4), "achieved": round((m - clean) / clean, 4)}
                log(f"        h264_420={crf:<3} MAD {m:7.4f}  {100 * (m - clean) / clean:+6.1f}%"
                    + ("  (4:2:0 floor: lossless at CRF 0)" if crf == 0 else ""))
            levels[condition]["h264_420_same_crf"] = twin

    shutil.rmtree(work, ignore_errors=True)
    out = {"clean_mad_pilot": round(clean, 4), "pilot_clips": pilot,
           "eval_clips": all_clips[args.pilot_clips:], "targets": targets,
           "conditions": levels}
    with open(args.levels, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    log(f"\n[ok] wrote {args.levels}")
    log("Calibration used the pilot clips ONLY. Evaluation runs on the remainder.")
    return out


def apply_mode(args) -> int:
    """Write one spectrum-shaped tree per condition, with severity as the level."""
    with open(args.levels, encoding="utf-8") as fh:
        cal = json.load(fh)
    with open(os.path.join(args.spectrum, "manifest.json"), encoding="utf-8") as fh:
        base = json.load(fh)
    subset = base["subset"]
    src_meta = {c["clip"]: c for c in base["clips"]}

    # Subsample the evaluation clips, evenly spaced. The clean spectrum is ordered by
    # background level, so even spacing stratifies across all five background bands rather
    # than taking a block of one. Using all 114 would cost 114 x 5 levels x 3 conditions
    # x 100 frames = 171,000 PNG writes (~26 GB) before a single inference runs; 24 clips
    # is what the plan specified and what the pairing makes sufficient.
    pool = cal["eval_clips"]
    n = min(args.eval_clips, len(pool)) if args.eval_clips > 0 else len(pool)
    step = len(pool) / n
    clips = [pool[int(i * step)] for i in range(n)]
    if args.select == "one-per-foreground":
        # Held-out confirmation (tasks.md 2026-10-20): one clip per distinct foreground, its
        # background band cycling, so every ladder is an independent subject. The calibrated
        # params are reused as they are; nothing is recalibrated on this spectrum.
        fgs = sorted({c["foreground_clip"] for c in base["clips"]})
        bands = sorted({c["level"] for c in base["clips"]})
        clips = [next(c["clip"] for c in base["clips"] if c["foreground_clip"] == fg
                      and c["level"] == bands[i % len(bands)]) for i, fg in enumerate(fgs)]
    levels_by_clip = {c["clip"]: c.get("level") for c in base["clips"]}
    spread = sorted({levels_by_clip.get(c) for c in clips})
    log(f"[apply] {len(clips)} of {len(pool)} evaluation clips, evenly spaced "
        f"(background levels represented: {spread})")

    wanted = set(args.conditions.split(","))
    conds = dict(cal["conditions"])
    if "jpeg420" in wanted:          # PLAN O: jpeg's calibrated qualities, at 4:2:0
        conds["jpeg420"] = cal["conditions"]["jpeg"]
    if "h264_420" in wanted:         # PLAN S3.3 addendum: h264's calibrated CRFs, at 4:2:0
        conds["h264_420"] = cal["conditions"]["h264"]
    for condition, spec in conds.items():
        if condition not in wanted:
            continue
        out_root = os.path.join(args.out, condition)
        manifest, next_id = [], 0
        for level, lv in enumerate([None] + spec["levels"], start=0):
            param = None if lv is None else lv["param"]
            log(f"[apply] {condition} L{level} param={param}")
            for clip in clips:
                new_id = f"{next_id:04d}"
                next_id += 1
                src = os.path.join(args.spectrum, subset, clip, "com")
                dst = os.path.join(out_root, subset, new_id, "com")
                if param is None:
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    write_degraded_clip(src, dst, condition, param, args.seed)
                manifest.append({
                    "clip": new_id, "level": level, "condition": condition,
                    "param": param,
                    "target_degradation": None if lv is None else lv["target"],
                    "source_clip": clip,
                    "foreground_clip": src_meta.get(clip, {}).get("foreground_clip"),
                    "background_category": src_meta.get(clip, {}).get("background_category"),
                })
        extra = {}
        if condition in H264_PIX:
            from capture_codec import ffmpeg_version
            extra = {"codec": f"libx264 CRF, {H264_PIX[condition]}, preset medium, BT.709; "
                              f"{ffmpeg_version()}"}
        with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"subset": subset, "condition": condition,
                       "truth_root": os.path.abspath(args.spectrum),
                       "clips": manifest, **extra}, fh, indent=2)
        log(f"[ok] {condition}: {len(manifest)} clip-variants -> {out_root}")

    log("\nGround truth was NOT copied: alpha is a property of the scene and the "
        "degradation is a capture artifact. Validate with:\n"
        "  validate_spectrum.py --spectrum <out>/<condition> --truth <clean spectrum>")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["calibrate", "apply"])
    ap.add_argument("--spectrum", required=True, help="the clean spectrum built earlier")
    ap.add_argument("--out", help="output root (apply mode)")
    ap.add_argument("--levels", default="capture_levels.json")
    ap.add_argument("--eval-clips", type=int, default=24,
                    help="evaluation clips to use, evenly spaced across the background "
                         "levels. 0 uses all of them, which is ~171,000 PNG writes.")
    ap.add_argument("--conditions", default="noise,blur,jpeg")
    ap.add_argument("--select", default="spaced", choices=["spaced", "one-per-foreground"],
                    help="apply mode: evenly spaced eval clips (Tier A), or one per foreground")
    ap.add_argument("--targets", default="0.10,0.20,0.30,0.40")
    ap.add_argument("--pilot-clips", type=int, default=6,
                    help="clips reserved for calibration and excluded from evaluation")
    ap.add_argument("--pilot-frames", type=int, default=30,
                    help="frames per clip during calibration, taken from the MIDDLE of each "
                         "clip to avoid recurrent warm-up. The full-length measurement is "
                         "validate_spectrum's job; at 100 frames calibration took hours of "
                         "PNG I/O.")
    ap.add_argument("--checkpoint",
                    default=os.path.join(os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__))), "rvm_mobilenetv3.pth"))
    ap.add_argument("--variant", default="mobilenetv3")
    ap.add_argument("--downsample-ratio", type=float, default=None)
    ap.add_argument("--seq-chunk", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "calibrate":
        calibrate(args)
        return 0
    if not args.out:
        raise SystemExit("--out is required in apply mode")
    return apply_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
