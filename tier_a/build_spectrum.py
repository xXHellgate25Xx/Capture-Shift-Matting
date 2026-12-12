"""Build the Tier-A graded shift spectrum by driving RVM's own compositing script.

WHAT THIS IS FOR
    RQ3 scores six arms on composites whose background shift is graded. `grade_backgrounds.py`
    produced the grading; this turns it into clips on disk.

    The composites come from RVM's `evaluation/generate_videomatte_with_background_image.py`,
    invoked as a **subprocess and never edited**. That is deliberate on two counts: the
    baseline's own tooling defines the conventions the numbers will be compared against,
    and RVM is GPL-3.0 while MatAnyone (Track B) is S-Lab non-commercial, so the two must
    never end up in one distributed work. This wrapper lives in the RVM repo for that
    reason.

THE PAIRING PROPERTY, WHICH IS THE POINT OF THE DESIGN
    Every band is generated from the SAME foreground clips, so each subject appears once
    at every shift level. Differences along the axis are then attributable to the
    background rather than to who happens to be in the shot -- which is what makes the
    five levels comparable at all, given that per-clip variance would otherwise swamp the
    effect.

    Two details make the pairing exact rather than approximate, and both are fragile:

    1. Each band directory holds the SAME NUMBER of background images. RVM's generator
       seeds `random` once and shuffles the background list before drawing each clip's
       temporal window, so an unequal list length would consume a different amount of
       randomness and desynchronise the windows across bands.
    2. Exactly `--num-frames + 1` frames are staged per foreground clip, so the
       generator's `base_t = random.choice(range(len - num_frames))` has exactly one
       choice. The window is the clip's opening, identically for every band, and
       extraction shrinks from the whole archive to what is actually composited.

THE LAYOUT
    RVM's generator writes clip-major (`out/NNNN/{fgr,pha,com,bgr}/TTTT.png`) and
    `evaluate_hr.py` reads exactly that (`pred_dir/<dataset>/<clip>/pha/<frame>`,
    evaluate_hr.py:110). They compose. This wrapper only renumbers clips into one global
    index space so five separately-generated bands share a single subset.

    Note the module docstring at the top of `evaluate_hr.py` draws a *different*,
    modality-major tree. It contradicts the code and is wrong; an earlier version of this
    wrapper followed it and transposed the output into a layout the evaluator cannot
    read.

USAGE
    python build_spectrum.py --grading grading.json \
        --videomatte "D:/.../VideoMatte240K_JPEG_SD.tar" \
        --tcb-dir "D:/.../TCB/Flickr/Cleaned" \
        --out ../../matting-data/tier_a_sd --resize 512 288
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import zipfile
from typing import Dict, List

GENERATOR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "evaluation", "generate_videomatte_with_background_image.py")
IMG_EXT = (".jpg", ".jpeg", ".png")


def log(msg: str) -> None:
    """Print immediately; see grade_backgrounds.log for why the flush matters."""
    print(msg, flush=True)


def _index_frames(tar_path: str, split: str, need: int, n_clips: int,
                  allowed=None) -> Dict[str, List[str]]:
    """Pass 1: read member NAMES only, and pick exact frames per clip.

    Two passes are necessary because **the archive does not store frames in order**. A
    listing of VideoMatte240K begins `fgr/0000/00128.jpg`, `00549.jpg`, `00598.jpg` -- so
    "take the first N frames encountered" gives a different arbitrary subset for `fgr`
    than for `pha`. RVM's generator lists frame names from `fgr` and opens those same
    names under `pha`, which then raises FileNotFoundError on the first mismatch. That is
    exactly how the 2026-09-23 run failed.

    So: index names first, intersect the two modalities per clip, and only then extract
    the first `need` names that exist in BOTH. Nothing is written in this pass.
    """
    seen: Dict[str, Dict[str, set]] = {}
    total = os.path.getsize(tar_path)
    seen_bytes = 0
    log(f"[stage] pass 1/2: indexing frame names ({total / 1e9:.1f} GB, no extraction)")

    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            seen_bytes += member.size
            if not member.isfile() or not member.name.lower().endswith(IMG_EXT):
                continue
            parts = member.name.split("/")
            if len(parts) < 5:
                continue
            _, sp, modality, clip, fname = parts[-5:]
            if sp != split or modality not in ("fgr", "pha"):
                continue
            if allowed is not None and clip not in allowed:      # --foreground-pool
                continue
            rec = seen.setdefault(clip, {"fgr": set(), "pha": set()})
            rec[modality].add(fname)

            ready = sum(1 for r in seen.values() if len(r["fgr"] & r["pha"]) >= need)
            if ready >= n_clips:
                log(f"        {100.0 * seen_bytes / total:5.1f}%  {ready} usable clips "
                    f"indexed, stopping early")
                break

    chosen: Dict[str, List[str]] = {}
    for clip in sorted(seen):
        common = sorted(seen[clip]["fgr"] & seen[clip]["pha"])
        if len(common) >= need:
            chosen[clip] = common[:need]
        if len(chosen) >= n_clips:
            break
    log(f"[stage] {len(chosen)} clips have >= {need} frames present in both fgr and pha")
    return chosen


def stage_foregrounds(tar_path: str, split: str, n_clips: int, num_frames: int,
                      dest: str, allowed=None) -> List[str]:
    """Extract `num_frames + 1` matched frames for `n_clips` clips into `dest`.

    Layout produced is what the generator expects: `dest/{fgr,pha}/<clip>/<frame>.jpg`,
    with **identical frame names under both modalities** -- see `_index_frames` for why
    that is not automatic.

    Only a fixed-length window is staged, which is what pins the generator's
    `base_t = random.choice(range(len - num_frames))` to a single choice; see the module
    docstring on the pairing property.
    """
    need = num_frames + 1
    chosen = _index_frames(tar_path, split, need, n_clips, allowed)
    if not chosen:
        raise RuntimeError(
            f"no clip in split '{split}' has {need} frames present in both fgr and pha. "
            f"Check --split, or lower --num-frames.")

    wanted = {(clip, m, f) for clip, frames in chosen.items()
              for m in ("fgr", "pha") for f in frames}
    total = os.path.getsize(tar_path)
    seen_bytes = 0
    written = 0
    log(f"[stage] pass 2/2: extracting {len(wanted)} frames "
        f"({len(chosen)} clips x {need} x 2)")

    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            seen_bytes += member.size
            if not member.isfile() or not member.name.lower().endswith(IMG_EXT):
                continue
            parts = member.name.split("/")
            if len(parts) < 5:
                continue
            _, sp, modality, clip, fname = parts[-5:]
            if sp != split or (clip, modality, fname) not in wanted:
                continue
            out_dir = os.path.join(dest, modality, clip)
            os.makedirs(out_dir, exist_ok=True)
            fh = tf.extractfile(member)
            if fh is None:
                continue
            with open(os.path.join(out_dir, fname), "wb") as w:
                w.write(fh.read())
            written += 1
            if written % 500 == 0:
                log(f"        {100.0 * seen_bytes / total:5.1f}%  {written}/{len(wanted)} frames")
            if written >= len(wanted):
                log(f"        {100.0 * seen_bytes / total:5.1f}%  all frames extracted, "
                    f"stopping early")
                break

    kept = _verify_staging(dest, sorted(chosen), need)
    log(f"[stage] {len(kept)} foreground clips staged and verified")
    if len(kept) < n_clips:
        log(f"        WARNING: asked for {n_clips}, got {len(kept)}. The spectrum is still "
            f"valid but less powered per level.")
    return kept


def _verify_staging(dest: str, clips: List[str], need: int) -> List[str]:
    """Drop any clip whose fgr and pha frame names do not match exactly.

    The guard that was missing when the 2026-09-23 run failed. A mismatch here is not
    recoverable later: the generator would read frame names from one modality and open
    them under the other, so it must be caught before anything is composited.
    """
    kept = []
    for clip in clips:
        names = {}
        for m in ("fgr", "pha"):
            d = os.path.join(dest, m, clip)
            names[m] = set(os.listdir(d)) if os.path.isdir(d) else set()
        if names["fgr"] == names["pha"] and len(names["fgr"]) >= need:
            kept.append(clip)
        else:
            only_f = len(names["fgr"] - names["pha"])
            only_p = len(names["pha"] - names["fgr"])
            log(f"        dropped {clip}: {len(names['fgr'])} fgr / {len(names['pha'])} pha"
                f" frames, {only_f} fgr-only, {only_p} pha-only")
            for m in ("fgr", "pha"):
                shutil.rmtree(os.path.join(dest, m, clip), ignore_errors=True)
    return kept


def stage_backgrounds(tcb_dir: str, categories: List[str], count: int, dest: str,
                      rng: random.Random) -> List[str]:
    """Extract exactly `count` background images for one band into a flat directory.

    Exactly `count`, drawn round-robin across the band's categories so no single category
    dominates a level. The equal count across bands is load-bearing for the pairing
    property -- see the module docstring.
    """
    os.makedirs(dest, exist_ok=True)
    pools = []
    for cat in categories:
        zp = os.path.join(tcb_dir, cat + ".zip")
        with zipfile.ZipFile(zp) as zf:
            names = sorted(i.filename for i in zf.infolist()
                           if not i.is_dir() and i.filename.lower().endswith(IMG_EXT))
        rng.shuffle(names)
        pools.append((zp, names))

    written: List[str] = []
    idx = 0
    while len(written) < count:
        zp, names = pools[idx % len(pools)]
        cycle = idx // len(pools)
        idx += 1
        if cycle >= len(names):
            if all(len(n) <= cycle for _, n in pools):
                raise RuntimeError(f"band {categories} has only {len(written)} images, "
                                   f"needed {count}")
            continue
        cat = os.path.splitext(os.path.basename(zp))[0]
        # Category is encoded in the filename: it is the only per-clip provenance that
        # survives the generator, which reports nothing about which background it used.
        out_name = f"{cat}__{len(written):04d}{os.path.splitext(names[cycle])[1]}"
        with zipfile.ZipFile(zp) as zf, open(os.path.join(dest, out_name), "wb") as w:
            w.write(zf.read(names[cycle]))
        written.append(out_name)
    return written


def copy_staged_backgrounds(src_dir: str, count: int, dest: str) -> List[str]:
    """Use backgrounds staged earlier (e.g. by data/backgrounds/download_backgrounds.py).

    PLAN R2 (tasks.md 2026-12-11): stage_backgrounds() draws from the FULL TCB category zips, which
    are not redistributed. The released list names every staged file (bg_L<n>/<Category>__NNNN.jpg)
    and its Flickr photo; given the same files under the same names, RVM's generator draws exactly
    the same composites. The folder must hold exactly `count` images.
    """
    names = sorted(n for n in os.listdir(src_dir) if n.lower().endswith(IMG_EXT))
    if len(names) != count:
        raise SystemExit(f"{src_dir}: {len(names)} staged backgrounds, expected {count}")
    os.makedirs(dest, exist_ok=True)
    stray = sorted(set(os.listdir(dest)) - set(names))
    if stray:
        raise SystemExit(f"{dest} already holds other files ({stray[:3]}); use a fresh --out")
    for n in names:
        shutil.copyfile(os.path.join(src_dir, n), os.path.join(dest, n))
    return names


def stage_flat_backgrounds(src_dir: str, count: int, dest: str, rng: random.Random) -> List[str]:
    """Stage `count` background images from a FLAT directory, for the isolation test.

    Built to answer one question: validation and the Tier-A spectrum differ in four ways at
    once -- background source (DVM video frames vs TCB photos), resolution (512x512 vs
    512x288), compositing pipeline, and augmentation. The trained layer is excellent on the
    first and 27% worse than stock on the second, and attributing that to background source
    was a guess.

    Rebuilding the spectrum with DVM stills, through this same pipeline at this same
    resolution with no augmentation, changes ONLY the background source. If the layer is
    healthy there, the source is confirmed; if it still fails, the source is innocent.
    """
    os.makedirs(dest, exist_ok=True)
    names = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(IMG_EXT))
    if len(names) < count:
        raise RuntimeError(f"{src_dir} has {len(names)} images, need {count}")
    rng.shuffle(names)
    written = []
    for i, n in enumerate(names[:count]):
        out = os.path.join(dest, f"dvm__{i:04d}{os.path.splitext(n)[1]}")
        if not os.path.exists(out):
            with open(os.path.join(src_dir, n), "rb") as r, open(out, "wb") as w:
                w.write(r.read())
        written.append(out)
    return written


def run_generator(videomatte_dir: str, bg_dir: str, out_dir: str, n_samples: int,
                  num_frames: int, resize) -> None:
    """Invoke RVM's generator as a subprocess. It is never imported and never edited.

    Importing is not an option: the script runs argparse at module level, so it would
    parse this wrapper's argv.
    """
    cmd = [sys.executable, GENERATOR,
           "--videomatte-dir", videomatte_dir,
           "--background-dir", bg_dir,
           "--num-samples", str(n_samples),
           "--num-frames", str(num_frames),
           "--out-dir", out_dir]
    if resize:
        cmd += ["--resize", str(resize[0]), str(resize[1])]
    log("        " + " ".join(cmd[1:]))
    subprocess.run(cmd, check=True)


def bridge_layout(staging: str, eval_root: str, subset: str, start: int) -> List[str]:
    """Move one band's clips into the shared subset, renumbering into a global index.

    `out/NNNN/<modality>/` becomes `<eval_root>/<subset>/<NNNN>/<modality>/` -- the SAME
    clip-major shape the generator emits, only renumbered so bands generated separately
    share one index space and `evaluate_hr.py` can run once over all of them.

    An earlier version transposed this into modality-major
    (`<subset>/<modality>/<NNNN>/`) on the strength of the directory tree drawn in
    `evaluate_hr.py`'s module docstring. **That docstring contradicts the code.** The code
    reads `pred_dir/<dataset>/<clip>/pha/<frame>` (evaluate_hr.py:110), i.e. clip-major,
    which is what the generator already writes. The two scripts compose; transposing broke
    them apart. Trust the code, not the drawing.

    Directory renames, not copies: no image data is duplicated, and the generator's
    relative `bgr` symlinks keep pointing at frame 0 of their own directory.
    """
    moved = []
    for i, clip in enumerate(sorted(os.listdir(staging))):
        src_clip = os.path.join(staging, clip)
        if not os.path.isdir(src_clip):
            continue
        new_id = f"{start + i:04d}"
        dst = os.path.join(eval_root, subset, new_id)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src_clip, dst)
        moved.append(new_id)
    return moved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grading", default="grading.json",
                    help="output of grade_backgrounds.py; defines the bands")
    ap.add_argument("--videomatte", required=True, help="VideoMatte240K_JPEG_{SD,HD}.tar")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--tcb-dir", help="directory of TCB category zips")
    ap.add_argument("--background-dir", default=None,
                    help="FLAT directory of background images, used instead of the graded "
                         "TCB bands. Produces a single-level tree -- for the isolation test "
                         "that varies background source alone. See stage_flat_backgrounds.")
    ap.add_argument("--staged-backgrounds", default=None,
                    help="folder with bg_L1..bg_L5 of already staged backgrounds (the released "
                         "download script writes it); replaces --tcb-dir and reproduces the "
                         "published sets exactly")
    ap.add_argument("--out", required=True, help="root of the spectrum to build")
    ap.add_argument("--subset", default="videomatte_static",
                    help="TCB is stills, so these are static-background composites; do not "
                         "call them videomatte_motion, which means video backgrounds")
    ap.add_argument("--num-clips", type=int, default=24,
                    help="foreground clips per band; 24 x 5 bands = 120 composites")
    ap.add_argument("--num-frames", type=int, default=100)
    ap.add_argument("--resize", type=int, nargs=2, default=None,
                    help="W H, e.g. 512 288 for SD. Omit to keep source resolution.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--foreground-pool", default="first", choices=["first", "heldout_unused"],
                    help="heldout_unused: only held-out clips no spectrum has used (tasks.md "
                         "2026-10-20, held-out confirmation); needs --partition")
    ap.add_argument("--partition", default="foreground_partition.json")
    ap.add_argument("--keep-staging", action="store_true",
                    help="keep the staged foregrounds for a later rebuild at another size")
    args = ap.parse_args()

    if not os.path.exists(GENERATOR):
        raise SystemExit(f"RVM generator not found at {GENERATOR}")

    with open(args.grading, encoding="utf-8") as fh:
        grading = json.load(fh)
    if args.background_dir:
        bands = [{"level": 1, "members": ["flat"], "mean_distance": 0.0}]
        log(f"[info] ISOLATION MODE: one level, backgrounds from {args.background_dir}")
    else:
        if not args.tcb_dir and not args.staged_backgrounds:
            raise SystemExit("--tcb-dir or --staged-backgrounds is required unless --background-dir is given")
        bands = grading["bands"]
        log(f"[info] {len(bands)} bands from {args.grading}: "
            + "; ".join(f"L{b['level']}({len(b['members'])} cats)" for b in bands))

    rng = random.Random(args.seed)
    fg_dir = os.path.join(args.out, "_staging", "foregrounds")
    os.makedirs(fg_dir, exist_ok=True)

    existing = (sorted(os.listdir(os.path.join(fg_dir, "fgr")))
                if os.path.isdir(os.path.join(fg_dir, "fgr")) else [])
    clips = []
    if existing:
        # Re-verify rather than trust: staging left by an earlier version of this script
        # can have mismatched fgr/pha frame names, which is silent here and fatal inside
        # the generator.
        log(f"[stage] found {len(existing)} staged clips, verifying")
        clips = _verify_staging(fg_dir, existing, args.num_frames + 1)
        if len(clips) < len(existing):
            log(f"        {len(existing) - len(clips)} were unusable and were removed")
        if not clips:
            log("        none usable; restaging from the archive")
    allowed = None
    if args.foreground_pool == "heldout_unused":
        with open(args.partition, encoding="utf-8") as fh:
            part = json.load(fh)
        allowed = set(part["heldout"]) - set(part["spectrum_in_use"])
        log(f"[info] foreground pool: {len(allowed)} held-out clips no spectrum has used")
        if clips and not set(clips) <= allowed:
            raise SystemExit("staged foregrounds outside the held-out pool; use a fresh --out")
    if not clips:
        clips = stage_foregrounds(args.videomatte, args.split, args.num_clips,
                                  args.num_frames, fg_dir, allowed)
    if not clips:
        raise SystemExit("no foreground clips staged; check --videomatte and --split")

    manifest = []
    next_id = 0
    for band in bands:
        level = band["level"]
        log(f"\n[build] L{level}  {', '.join(band['members'])}")
        bg_dir = os.path.join(args.out, "_staging", f"bg_L{level}")
        if args.background_dir:
            backgrounds = [os.path.basename(p) for p in
                           stage_flat_backgrounds(args.background_dir, len(clips),
                                                  bg_dir, rng)]
        elif args.staged_backgrounds:
            backgrounds = copy_staged_backgrounds(
                os.path.join(args.staged_backgrounds, f"bg_L{level}"), len(clips), bg_dir)
        else:
            backgrounds = stage_backgrounds(args.tcb_dir, band["members"], len(clips),
                                            bg_dir, rng)
        log(f"        {len(backgrounds)} backgrounds staged")

        staging = os.path.join(args.out, "_staging", f"gen_L{level}")
        shutil.rmtree(staging, ignore_errors=True)
        run_generator(fg_dir, bg_dir, staging, len(clips), args.num_frames, args.resize)

        # Replay the generator's own shuffle to recover which background each sample used.
        # It reports nothing itself, and `random.seed(10)` at its module level plus this
        # fixed listdir order makes the draw reproducible. If a future RVM version changes
        # that seed or the shuffle, this mapping silently goes wrong -- the category prefix
        # baked into each staged filename is the check that would catch it.
        replay = random.Random(10)
        bg_order = os.listdir(bg_dir)
        replay.shuffle(bg_order)

        ids = bridge_layout(staging, args.out, args.subset, next_id)
        for i, clip_id in enumerate(ids):
            bg = bg_order[i] if i < len(bg_order) else None
            manifest.append({
                "clip": clip_id,
                "level": level,
                "band_categories": band["members"],
                "band_mean_distance": band["mean_distance"],
                "foreground_clip": clips[i % len(clips)],
                "background_file": bg,
                "background_category": bg.split("__")[0] if bg else None,
                "num_frames": args.num_frames,
            })
        next_id += len(ids)
        log(f"        wrote {len(ids)} clips -> {args.subset}/*/{ids[0]}..{ids[-1]}")

    man_path = os.path.join(args.out, "manifest.json")
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump({
            "subset": args.subset,
            "resize": args.resize,
            "num_frames": args.num_frames,
            "clips_per_level": len(clips),
            "grading": os.path.abspath(args.grading),
            "generator": GENERATOR,
            "foreground_pool": args.foreground_pool, "seed": args.seed,
            "clips": manifest,
        }, fh, indent=2)

    if not args.keep_staging:
        shutil.rmtree(os.path.join(args.out, "_staging"), ignore_errors=True)
        log("\n[info] staging removed (--keep-staging to keep it for an HD rebuild)")

    log(f"\n[ok] {len(manifest)} clips across {len(bands)} levels -> {args.out}")
    log(f"[ok] manifest -> {man_path}")
    log("\nThe spectrum is built, NOT validated. Run validate_spectrum.py before treating "
        "the levels as a shift axis: if stock RVM's error does not rise along them, the "
        "grading is an ordering of something that does not affect matting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
