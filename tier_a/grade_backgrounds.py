"""Order the TCB background categories by distance from RVM's training distribution.

WHAT THIS IS FOR
    Paper 1 (RQ3) claims that a test-time-trained layer recovers matting quality as inputs
    move away from the training distribution. That claim needs a *graded* shift axis, and
    the grade has to be a measured quantity -- ordering TCB's 12 categories by name
    (interior -> outdoor) assumes what shift means instead of measuring it.

    Shift is only meaningful relative to what the model actually saw, so the axis here is
    distance from RVM's own training backgrounds. Which clips those are is not a judgement
    call: `documentation/misc/dvm_background_train_clips.txt` enumerates them, so the
    reference distribution is pinned by RVM's own manifest and is auditable by anyone
    holding this repo.

WHAT IT DOES NOT ESTABLISH
    A distance ordering is a hypothesis about difficulty, not evidence of it. Whether this
    axis is a *shift* axis is decided by `validate_spectrum.py`, which runs stock RVM
    across the built spectrum and checks that error rises monotonically along it. If it
    does not, this ordering is not wrong so much as irrelevant, and the design needs
    rework before six arms are scored against it.

THE STATISTIC
    Per image: RGB marginal histograms plus a gradient-magnitude histogram (clutter), all
    computed after resizing to a fixed short side. The resize is load-bearing -- gradient
    magnitude scales with resolution, and TCB images vary in size, so without it the axis
    would partly rank categories by how large their JPEGs happen to be.

    Per category: aggregate those histograms and take the 1-D Wasserstein-1 distance to
    the reference aggregate. W1 on a histogram is the L1 distance between CDFs, which
    needs no SciPy and stays interpretable in bin units. Colour (the mean of R, G, B) and
    clutter (gradient) each carry half the total.

    Two corrections from the 2026-09-23 run, both of which had made the axis colour-only
    (clutter supplied 2.6% of the distance mass): gradient magnitude is binned on log1p
    rather than linearly over [0, 255], where ~29 of 32 bins sat empty; and the weighting
    is 50/50 rather than a flat mean over four channels, which gave colour 75% by
    construction. The script now prints the per-channel mass share on every run, so a
    collapsed channel is visible immediately rather than on inspection.

GRADED LEVELS
    The 12 categories do not carry 12 distinguishable levels -- on the first run, 10 of 11
    adjacent pairs sat within pooled bootstrap sigma of each other. The ordering is split
    into `--bands` levels by exact 1-D k-means (Jenks natural breaks): optimal,
    deterministic, no hyperparameters. Splitting at the largest gaps was tried first and
    produced 7/2/1/1/1 on real data, because the distances are right-skewed.

SAMPLE-SIZE ROBUSTNESS
    TCB categories are unequal (Beach 175 images, bathroom 457). A larger category
    estimates its histogram better and would therefore look systematically closer to the
    reference for reasons that have nothing to do with shift. Every category is sampled to
    the same count -- the smallest category's -- and the distance is bootstrapped so the
    spread is reported alongside the point estimate.

USAGE
    python grade_backgrounds.py \
        --tcb-dir "D:/Bach_Khoa/Thac_si/Dataset/Train Dataset/TCB/Flickr/Cleaned" \
        --reference "D:/Bach_Khoa/Thac_si/Dataset/Train Dataset/BackgroundVideosTrain.tar" \
        --manifest ../documentation/misc/dvm_background_train_clips.txt \
        --out grading.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tarfile
import zipfile
from typing import Dict, List

import numpy as np

from bg_features import (CHANNELS, GRAD_BINNING, N_BINS, SHORT_SIDE, W_CLUTTER, W_COLOUR,
                         channel_mass_share, clutter_influence, distance,
                         load_features)


def category_features(zip_path: str, n: int, rng: random.Random) -> np.ndarray:
    """Sample `n` images from a TCB category zip and return their (n, 4, N_BINS) features.

    Read straight from the archive: extracting all twelve categories would cost ~6.2 GB on
    disk for data used once.
    """
    label = os.path.splitext(os.path.basename(zip_path))[0]
    with zipfile.ZipFile(zip_path) as zf:
        names = [i.filename for i in zf.infolist()
                 if not i.is_dir() and i.filename.lower().endswith((".jpg", ".jpeg", ".png"))]
        names.sort()
        rng.shuffle(names)
        out: List[np.ndarray] = []
        for name in names:
            if len(out) >= n:
                break
            f = load_features(zf.read(name))
            if f is not None:
                out.append(f)
            if len(out) % 100 == 0 and len(out):
                log(f"       {label}: {len(out)}/{n} images")
    if not out:
        raise RuntimeError(f"no readable images in {zip_path}")
    return np.stack(out)


def log(msg: str) -> None:
    """Print immediately.

    Python block-buffers stdout when it is redirected, so without the flush a long silent
    phase looks identical to a hang -- which is exactly how the first version presented.
    """
    print(msg, flush=True)


def reference_features(path: str, clip_ids: set, n: int, rng: random.Random) -> np.ndarray:
    """Sample about `n` frames from RVM's training backgrounds, from a .tar or a directory.

    Sampling is by a per-clip quota decided BEFORE decoding, not by reservoir sampling
    over every frame. Reservoir sampling is the statistically tidier choice but it has to
    decode every candidate to consider it, which here means decoding every JPEG in a
    15.6 GB archive to keep 2000 of them -- tens of minutes of invisible work. Deciding
    first means the pass is I/O-bound rather than decode-bound.

    The quota takes each clip's opening frames. Within a DVM clip the background is the
    same scene throughout, so a temporal prefix and a random draw sample nearly the same
    distribution; spreading the quota across ALL manifest clips is what matters, and that
    is preserved.

    The archive is still read end to end -- a tar cannot be seeked in stream mode -- so
    expect the wall time of one full read. Use --reference-cache to pay it only once.
    """
    per_clip = max(1, -(-n // max(1, len(clip_ids))))          # ceil division
    log(f"[info] reference quota: {per_clip} frames from each of {len(clip_ids)} clips "
        f"(~{per_clip * len(clip_ids)} total)")

    out: List[np.ndarray] = []
    taken: Dict[str, int] = {}
    scanned = 0

    def offer(clip: str, data_fn) -> None:
        """Take this frame only if its clip is under quota; decode nothing otherwise."""
        nonlocal scanned
        scanned += 1
        if taken.get(clip, 0) >= per_clip:
            return
        f = load_features(data_fn())
        if f is None:
            return
        taken[clip] = taken.get(clip, 0) + 1
        out.append(f)

    if os.path.isdir(path):
        clips = [c for c in sorted(os.listdir(path))
                 if (not clip_ids or c in clip_ids) and os.path.isdir(os.path.join(path, c))]
        log(f"[info] reading reference from directory: {len(clips)} clips")
        for i, clip in enumerate(clips, 1):
            clip_dir = os.path.join(path, clip)
            for fn in sorted(os.listdir(clip_dir)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    offer(clip, lambda p=os.path.join(clip_dir, fn): open(p, "rb").read())
            if i % 20 == 0 or i == len(clips):
                log(f"       clips {i}/{len(clips)}  frames kept {len(out)}")
    else:
        total = os.path.getsize(path)
        log(f"[info] streaming {total / 1e9:.1f} GB from {os.path.basename(path)} "
            f"(one full pass; a tar cannot be seeked)")
        seen_bytes = 0
        with tarfile.open(path, "r|*") as tf:
            for member in tf:
                seen_bytes += member.size
                if not member.isfile():
                    continue
                parts = member.name.split("/")
                if len(parts) < 3 or not parts[-1].lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                clip = parts[-2]
                if clip_ids and clip not in clip_ids:
                    continue
                fh = tf.extractfile(member)
                if fh is not None:
                    offer(clip, fh.read)
                if scanned % 2000 == 0:
                    log(f"       {100.0 * seen_bytes / total:5.1f}%  "
                        f"scanned {scanned:>7}  kept {len(out):>5}  "
                        f"clips seen {len(taken):>4}/{len(clip_ids)}")

    if not out:
        raise RuntimeError(
            f"no frames sampled from {path}. Scanned {scanned} candidate frames -- if that "
            f"is 0, the archive layout is not <split>/<clip>/<frame>.jpg; if it is large, "
            f"none of the --manifest clip ids matched the directory names.")
    log(f"[info] reference: {len(out)} frames from {len(taken)} clips "
        f"({scanned} candidates scanned)")
    return np.stack(out)


def _jenks_cuts(d: List[float], k: int) -> List[int]:
    """Exact 1-D k-means (Jenks natural breaks) by dynamic programming.

    Returns the k-1 cut indices minimising total within-band sum of squares. Optimal,
    deterministic and hyperparameter-free; with 12 points and k=5 the DP is trivial.

    Splitting at the k-1 LARGEST GAPS was tried first and is not adequate. Distance
    distributions here are right-skewed, so every cut lands at the sparse far end: on the
    2026-09-23 numbers it gave bands of 7/2/1/1/1, and a seven-member "level" is not a
    graded level. Minimising within-band variance instead gave 3/4/3/1/1 with even
    spacing, matching the bands a human picked off the same data.
    """
    n = len(d)
    k = max(1, min(k, n))
    prefix = np.concatenate([[0.0], np.cumsum(d)])
    prefix_sq = np.concatenate([[0.0], np.cumsum(np.square(d))])

    def sse(i: int, j: int) -> float:
        """Within-segment sum of squares for d[i:j], from prefix sums."""
        m = j - i
        if m <= 1:
            return 0.0
        total = prefix[j] - prefix[i]
        return float(prefix_sq[j] - prefix_sq[i] - total * total / m)

    best = np.full((n + 1, k + 1), np.inf)
    back = np.zeros((n + 1, k + 1), dtype=int)
    best[0][0] = 0.0
    for j in range(1, n + 1):
        for b in range(1, k + 1):
            for i in range(b - 1, j):
                cost = best[i][b - 1] + sse(i, j)
                if cost < best[j][b]:
                    best[j][b] = cost
                    back[j][b] = i

    cuts, j = [], n
    for b in range(k, 0, -1):
        j = back[j][b]
        if j > 0:
            cuts.append(j)
    return sorted(cuts)


def assign_bands(results: Dict[str, dict], order: List[str], n_bands: int) -> List[dict]:
    """Split the sorted categories into `n_bands` graded levels.

    The honest response to the 2026-09-23 finding that 10 of 11 adjacent pairs sat within
    pooled bootstrap sigma of each other: the categories carry roughly this many
    distinguishable levels, not twelve. See `_jenks_cuts` for why the split minimises
    within-band variance rather than cutting at the largest gaps.
    """
    d = [results[n]["distance"] for n in order]
    cuts = _jenks_cuts(d, n_bands)

    bands, start = [], 0
    for cut in cuts + [len(order)]:
        members = order[start:cut]
        if members:
            vals = [results[m]["distance"] for m in members]
            bands.append({
                "level": len(bands) + 1,
                "members": members,
                "mean_distance": round(float(np.mean(vals)), 4),
                "min_distance": round(min(vals), 4),
                "max_distance": round(max(vals), 4),
            })
        start = cut

    for i in range(1, len(bands)):
        bands[i]["gap_from_previous"] = round(
            bands[i]["mean_distance"] - bands[i - 1]["mean_distance"], 4)
    return bands


def bootstrap(cat: np.ndarray, ref: np.ndarray, rounds: int,
              rng: np.random.Generator) -> Tuple[float, float]:
    """Bootstrap the mean distance, resampling the category with replacement.

    Reported because the point estimate alone invites treating a 0.2-bin gap between two
    categories as an ordering when it is inside the noise.
    """
    vals = []
    for _ in range(rounds):
        idx = rng.integers(0, len(cat), size=len(cat))
        vals.append(distance(cat[idx], ref)[0])
    return float(np.mean(vals)), float(np.std(vals))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tcb-dir", required=True, help="directory of TCB category .zip files")
    ap.add_argument("--reference", required=True,
                    help="BackgroundVideosTrain.tar, or an extracted directory")
    ap.add_argument("--manifest", required=True,
                    help="dvm_background_train_clips.txt -- which clips RVM trained on")
    ap.add_argument("--reference-samples", type=int, default=2000)
    ap.add_argument("--samples-per-category", type=int, default=0,
                    help="0 = use the smallest category's image count (recommended)")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--bands", type=int, default=5,
                    help="graded levels to split the ordering into; 5 is what the "
                         "2026-09-23 bootstrap spreads actually supported")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="grading.json")
    ap.add_argument("--reference-cache", default="reference_features.npy",
                    help="reuse the sampled reference features instead of re-reading the "
                         "archive; delete this file to force a fresh pass")
    ap.add_argument("--no-cache", action="store_true",
                    help="ignore and overwrite any existing --reference-cache")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    nprng = np.random.default_rng(args.seed)

    with open(args.manifest, encoding="utf-8") as fh:
        clip_ids = {line.strip() for line in fh if line.strip()}
    log(f"[info] reference manifest: {len(clip_ids)} training background clips")

    zips = sorted(f for f in os.listdir(args.tcb_dir) if f.lower().endswith(".zip"))
    if not zips:
        raise SystemExit(f"no category zips found in {args.tcb_dir}")

    counts = {}
    for z in zips:
        with zipfile.ZipFile(os.path.join(args.tcb_dir, z)) as zf:
            counts[z] = sum(1 for i in zf.infolist()
                            if not i.is_dir()
                            and i.filename.lower().endswith((".jpg", ".jpeg", ".png")))
    n_per_cat = args.samples_per_category or min(counts.values())
    log(f"[info] {len(zips)} categories, sizes {min(counts.values())}-{max(counts.values())}"
          f", sampling {n_per_cat} each")

    # The reference pass reads the whole archive, so cache it: every later re-run (a
    # different bin count, more bootstrap rounds, a fixed bug in the distance) would
    # otherwise repeat it for an identical result.
    # The cache holds FEATURES, not frames, so it is only valid for the binning that
    # produced it. Changing N_BINS, SHORT_SIDE or the gradient range silently invalidates
    # it, and a stale load would compare new category features against old reference
    # features -- a wrong answer with no error. Stamp the config and check it.
    cache_key = {"n_bins": N_BINS, "short_side": SHORT_SIDE, "channels": list(CHANNELS),
                 "grad_binning": GRAD_BINNING,
                 "reference": os.path.basename(args.reference), "seed": args.seed,
                 "reference_samples": args.reference_samples}
    key_path = (args.reference_cache + ".key.json") if args.reference_cache else None

    cached = None
    if args.reference_cache and os.path.exists(args.reference_cache) and not args.no_cache:
        stale = "no config stamp (written by an older version)"
        if key_path and os.path.exists(key_path):
            with open(key_path, encoding="utf-8") as fh:
                old = json.load(fh)
            stale = None if old == cache_key else \
                f"config changed: {[k for k in cache_key if old.get(k) != cache_key[k]]}"
        if stale is None:
            cached = np.load(args.reference_cache)
            log(f"[info] reference: loaded {len(cached)} cached frames from "
                f"{args.reference_cache} (--no-cache to redo the pass)")
        else:
            log(f"[info] ignoring cache -- {stale}; re-reading the archive")

    if cached is not None:
        ref = cached
    else:
        ref = reference_features(args.reference, clip_ids, args.reference_samples, rng)
        if args.reference_cache:
            np.save(args.reference_cache, ref)
            with open(key_path, "w", encoding="utf-8") as fh:
                json.dump(cache_key, fh, indent=2)
            log(f"[info] cached reference features -> {args.reference_cache}")

    log(f"\n[info] grading {len(zips)} categories against the reference")
    results = {}
    for ci, z in enumerate(zips, 1):
        name = os.path.splitext(z)[0]
        log(f"  [{ci}/{len(zips)}] {name}")
        cat = category_features(os.path.join(args.tcb_dir, z), n_per_cat, rng)
        point, per_channel = distance(cat, ref)
        mean, std = bootstrap(cat, ref, args.bootstrap, nprng)
        results[name] = {
            "distance": round(point, 4),
            "bootstrap_mean": round(mean, 4),
            "bootstrap_std": round(std, 4),
            "per_channel": {k: round(v, 4) for k, v in per_channel.items()},
            "images_available": counts[z],
            "images_sampled": len(cat),
        }
        log(f"  {name:<14} {point:7.3f}  +/-{std:5.3f}   "
              + "  ".join(f"{k}={v:6.3f}" for k, v in per_channel.items()))

    order = sorted(results, key=lambda k: results[k]["distance"])
    bands = assign_bands(results, order, args.bands)
    payload = {
        "config": {
            "seed": args.seed,
            "n_bins": N_BINS,
            "short_side": SHORT_SIDE,
            "channels": list(CHANNELS),
            "grad_binning": GRAD_BINNING,
            "weighting": f"colour {W_COLOUR:.2f} / clutter {W_CLUTTER:.2f}",
            "n_bands": args.bands,
            "reference": os.path.basename(args.reference),
            "reference_clips": len(clip_ids),
            "reference_samples": len(ref),
            "samples_per_category": n_per_cat,
            "bootstrap_rounds": args.bootstrap,
            "metric": "mean 1-D Wasserstein-1 over channel histograms, in bin units",
        },
        "ordering_near_to_far": order,
        "bands": bands,
        "categories": results,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    log(f"\n[ok] wrote {args.out}")
    log("Ordering, nearest to RVM's training backgrounds first:")
    for i, name in enumerate(order):
        r = results[name]
        log(f"  {i + 1:>2}. {name:<14} {r['distance']:7.3f} +/-{r['bootstrap_std']:.3f}"
            f"   colour {r['per_channel']['_colour_mean']:6.3f}  "
            f"clutter {r['per_channel']['grad']:6.3f}")

    # Channel shares are printed because a near-zero clutter share means the axis is not
    # measuring what it claims to. The first run read 2.6% here.
    shares = channel_mass_share([r["per_channel"] for r in results.values()])
    log("\nRaw histogram mass by channel (a channel near zero => its histogram collapsed):")
    log("  " + "   ".join(f"{k}={v:4.1f}%" for k, v in shares.items()))
    ci_mean, ci_min, ci_max = clutter_influence([r["per_channel"] for r in results.values()])
    log(f"Clutter's share of the WEIGHTED axis: {ci_mean:.1f}% mean "
        f"({ci_min:.1f}-{ci_max:.1f}% across categories). The raw share above is "
        f"pre-weighting and understates this.")

    log(f"\n{len(bands)} graded levels, split at the {len(bands) - 1} largest gaps:")
    for b in bands:
        gap = f"  (+{b['gap_from_previous']:.2f})" if "gap_from_previous" in b else ""
        log(f"  L{b['level']}  mean {b['mean_distance']:6.3f}{gap:<11} "
            f"{', '.join(b['members'])}")
    log("\nThis ordering is a HYPOTHESIS about shift, not evidence of it. "
          "validate_spectrum.py decides whether stock RVM's error actually rises along it; "
          "if it does not, the axis is not a shift axis and the design needs rework before "
          "any arm is scored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
