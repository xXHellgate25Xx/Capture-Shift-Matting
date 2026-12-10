"""Stage the training data for the TTT layer, and fix the train/held-out partition.

WHAT THIS PROTECTS AGAINST
    The Tier-A spectrum is built from VideoMatte240K's **train** split. Training the TTT
    layer on that split, as RVM's own recipe does, would train it on the exact footage the
    arms are scored on. Every arm-2 number would be contaminated.

    So the partition is decided here, once, and written to `foreground_partition.json`:
    120 clips held out (the 24 the current spectrum uses, plus enough more that a future
    spectrum -- more clips, the HD rebuild, a new axis -- can draw held-out footage without
    retraining), and the rest available for training. The trainer reads this file and
    refuses to start if it is training on anything in the held-out list.

    A second leak, found later: the spectrum's BACKGROUNDS are TCB stills. So TCB is
    reserved entirely for evaluation and never staged here. Training backgrounds come from
    `BackgroundVideosTrain`, validation from `BackgroundVideosTest` -- RVM's own held-out
    split, which is not used in its training either.

SCALE, STATED BEFORE ANYTHING IS WRITTEN
    These archives hold a lot of small files: DVM is 3,117 background clips and VM240K's
    train split is 480 foreground clips of several hundred frames each. Extracting
    everything would be hundreds of thousands of files on storage this project has already
    measured as slow. The defaults therefore stage a subset, and the planned file count is
    printed before any extraction begins -- read it and abort if it is not what you want.

    Extraction is resumable: a clip already present on disk is skipped.

USAGE
    python prepare_training_data.py --spectrum D:/.../tier_a_sd \
        --dataset-root "D:/Bach_Khoa/Thac_si/Dataset" --out D:/.../matting-data
"""

from __future__ import annotations

import argparse
import json
import os
import tarfile
import zipfile
from typing import Dict, List, Set

IMG_EXT = (".jpg", ".jpeg", ".png")


def log(msg: str) -> None:
    """Print immediately; a silent extraction is indistinguishable from a hang."""
    print(msg, flush=True)


# ----------------------------------------------------------------------------------
# the partition
# ----------------------------------------------------------------------------------

def build_partition(spectrum: str, all_clips: List[str], n_heldout: int,
                    out_path: str) -> Dict:
    """Decide the held-out foreground clips once and record them.

    The clips the current spectrum uses are held out by necessity. The rest of the
    held-out block is spread evenly across the remaining ids rather than taken as a
    contiguous tail, so the reserve is representative of the dataset rather than of
    whatever happens to sit at one end of it.
    """
    with open(os.path.join(spectrum, "manifest.json"), encoding="utf-8") as fh:
        in_use = sorted({c["foreground_clip"] for c in json.load(fh)["clips"]})
    log(f"[partition] {len(in_use)} foreground clips are used by the current spectrum")

    remaining = [c for c in all_clips if c not in in_use]
    need = max(0, n_heldout - len(in_use))
    step = len(remaining) / need if need else 0
    extra = [remaining[int(i * step)] for i in range(need)] if need else []

    heldout = sorted(set(in_use) | set(extra))
    train = sorted(set(all_clips) - set(heldout))
    payload = {
        "source": "VideoMatte240K train split",
        "rationale": ("held out so the TTT layer is never trained on footage the arms are "
                      "scored on; sized to leave room for future spectra"),
        "spectrum_in_use": in_use,
        "heldout": heldout,
        "train": train,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    log(f"[partition] {len(heldout)} held out, {len(train)} available for training "
        f"-> {out_path}")
    return payload


# ----------------------------------------------------------------------------------
# extraction
# ----------------------------------------------------------------------------------

def index_matched_frames(tar_path: str, split: str, wanted: Set[str],
                         cap: int) -> Dict[str, List[str]]:
    """Pass 1: names only. Return, per clip, frames present in BOTH fgr and pha.

    The intersection is not optional. This archive does not store frames in order -- a
    listing opens `fgr/0000/00128.jpg`, `00549.jpg`, `00598.jpg` -- so taking "the first N"
    per modality yields different frame names for fgr than for pha, and anything that reads
    a frame list from one and opens it under the other fails. That is exactly how the
    2026-09-23 spectrum build broke.
    """
    seen: Dict[str, Dict[str, set]] = {}
    total = os.path.getsize(tar_path)
    done_bytes = 0
    log(f"[index] reading names from {os.path.basename(tar_path)} "
        f"({total / 1e9:.1f} GB, no extraction)")
    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            done_bytes += member.size
            if not member.isfile() or not member.name.lower().endswith(IMG_EXT):
                continue
            parts = member.name.split("/")
            if len(parts) < 5:
                continue
            _, sp, modality, clip, fname = parts[-5:]
            if sp != split or modality not in ("fgr", "pha") or clip not in wanted:
                continue
            seen.setdefault(clip, {"fgr": set(), "pha": set()})[modality].add(fname)
    out = {}
    for clip, rec in seen.items():
        common = sorted(rec["fgr"] & rec["pha"])
        if common:
            out[clip] = common[:cap] if cap else common
    log(f"[index] {len(out)} clips indexed, "
        f"{sum(len(v) for v in out.values())} matched frames selected")
    return out


def extract_videomatte(tar_path: str, split: str, chosen: Dict[str, List[str]],
                       dest: str) -> None:
    """Pass 2: extract exactly the indexed frames into RVM's expected layout."""
    wanted = {(c, m, f) for c, frames in chosen.items()
              for m in ("fgr", "pha") for f in frames}
    total, written = len(wanted), 0
    log(f"[extract] {total} foreground/alpha frames -> {dest}")
    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith(IMG_EXT):
                continue
            parts = member.name.split("/")
            if len(parts) < 5:
                continue
            _, sp, modality, clip, fname = parts[-5:]
            if sp != split or (clip, modality, fname) not in wanted:
                continue
            out_dir = os.path.join(dest, modality, clip)
            out_path = os.path.join(out_dir, fname)
            if os.path.exists(out_path):
                written += 1
                continue
            os.makedirs(out_dir, exist_ok=True)
            fh = tf.extractfile(member)
            if fh is None:
                continue
            with open(out_path, "wb") as w:
                w.write(fh.read())
            written += 1
            if written % 2000 == 0:
                log(f"          {written}/{total}")
            if written >= total:
                break
    log(f"[extract] done, {written} frames")


def extract_backgrounds(tar_path: str, split_dir: str, clips: Set[str], dest: str,
                        cap: int) -> None:
    """Extract background video clips into `<dest>/<clip>/<frame>.jpg`."""
    os.makedirs(dest, exist_ok=True)
    per_clip: Dict[str, int] = {}
    written = 0
    log(f"[extract] backgrounds from {os.path.basename(tar_path)} -> {dest}")
    with tarfile.open(tar_path, "r|*") as tf:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith(IMG_EXT):
                continue
            parts = member.name.split("/")
            if len(parts) < 3:
                continue
            clip, fname = parts[-2], parts[-1]
            if clips and clip not in clips:
                continue
            if cap and per_clip.get(clip, 0) >= cap:
                continue
            out_path = os.path.join(dest, clip, fname)
            if not os.path.exists(out_path):
                os.makedirs(os.path.join(dest, clip), exist_ok=True)
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                with open(out_path, "wb") as w:
                    w.write(fh.read())
            per_clip[clip] = per_clip.get(clip, 0) + 1
            written += 1
            if written % 5000 == 0:
                log(f"          {written} frames, {len(per_clip)} clips")
    log(f"[extract] done, {written} frames across {len(per_clip)} clips")


def make_background_images(video_dir: str, dest: str, per_clip: int = 1) -> None:
    """Build a background-IMAGE set from still frames of the background videos.

    `VideoMatteDataset` requires `background_image_dir` and draws a static background for
    half of all samples, but RVM never published its image background set -- the
    documentation says the 8,000 crawled images "will not be published". The obvious
    substitute, TCB, is exactly what the evaluation spectrum composites against, so using
    it would reintroduce the leak the partition exists to prevent.

    Single frames lifted from the background *videos* are the clean answer: same
    distribution as RVM's video backgrounds, already on the training side of the split, and
    genuinely static.

    This is not a nicety. The Tier-A spectrum composites against TCB **stills**, so a model
    trained only on moving backgrounds would meet a static one for the first time at
    evaluation.
    """
    os.makedirs(dest, exist_ok=True)
    made = 0
    for clip in sorted(os.listdir(video_dir)):
        clip_dir = os.path.join(video_dir, clip)
        if not os.path.isdir(clip_dir):
            continue
        frames = sorted(f for f in os.listdir(clip_dir) if f.lower().endswith(IMG_EXT))
        for f in frames[:per_clip]:
            out = os.path.join(dest, f"{clip}_{f}")
            if not os.path.exists(out):
                with open(os.path.join(clip_dir, f), "rb") as r, open(out, "wb") as w:
                    w.write(r.read())
            made += 1
    log(f"[extract] {made} background images (stills from background videos) -> {dest}")


def extract_imagematte(zip_path: str, dest_root: str, misc_dir: str) -> None:
    """Extract ImageMatte using RVM's own train/valid file lists.

    WARNING -- what ships in this project's Dataset folder is NOT what this expects.
    Inspected 2026-09-26:

        ImageMatte.zip               ImageMatte/Test/{FG,GT,TRIPMAPS}/*.png   (1127 FG)
        ImageMatte_preprocessed.zip  ImageMatte/Test/{fgr,pha,alpha,tripmaps}/*.png (183)

    Both contain only a **Test** split, and only ~78 of RVM's 420 training basenames appear
    in either (RVM's lists are .jpg; these are .png). So this is the ImageMatte *evaluation*
    set -- the AIM and D646 test images -- not the training set RVM's stage 4 uses.

    Building the real training set means merging Distinctions-646 and Adobe Deep Image
    Matting (both on disk, as raw archives) and filtering to the 420 human samples RVM
    lists. That is a separate piece of work, and it feeds a stage that also needs HR 2048
    training, which does not fit 12 GB.

    This function therefore raises rather than silently writing nothing, which is what it
    did on the first run.
    """
    lists = {}
    for split in ("train", "valid"):
        p = os.path.join(misc_dir, f"imagematte_{split}.txt")
        with open(p, encoding="utf-8") as fh:
            lists[split] = {line.strip() for line in fh if line.strip()}
    log(f"[extract] ImageMatte: {len(lists['train'])} train / {len(lists['valid'])} valid "
        f"names from RVM's own lists")

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(IMG_EXT)]
        written = 0
        for n in names:
            parts = n.split("/")
            if len(parts) < 3:
                continue
            modality, base = parts[-2], parts[-1]
            if modality not in ("fgr", "pha"):
                continue
            split = ("train" if base in lists["train"]
                     else "valid" if base in lists["valid"] else None)
            if split is None:
                continue
            out_dir = os.path.join(dest_root, split, modality)
            out_path = os.path.join(out_dir, base)
            if os.path.exists(out_path):
                continue
            os.makedirs(out_dir, exist_ok=True)
            with open(out_path, "wb") as w:
                w.write(zf.read(n))
            written += 1
    if written == 0:
        raise SystemExit(
            f"ImageMatte: matched 0 images in {os.path.basename(zip_path)}. That archive "
            f"holds the ImageMatte TEST set (Test/FG, Test/GT), not the 420-image training "
            f"set RVM's lists name. Building the training set means merging "
            f"Distinctions-646 and Adobe Deep Image Matting and filtering to RVM's list. "
            f"Re-run with --skip-imagematte to stage video matting only.")
    log(f"[extract] ImageMatte done, {written} images")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", required=True, help="clean spectrum, for the in-use clips")
    ap.add_argument("--dataset-root", required=True, help="folder holding the archives")
    ap.add_argument("--out", required=True, help="matting-data root to create")
    ap.add_argument("--misc-dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "documentation", "misc"))
    ap.add_argument("--heldout", type=int, default=120,
                    help="foreground clips reserved from training, including those the "
                         "current spectrum already uses")
    ap.add_argument("--train-clips", type=int, default=200,
                    help="training foreground clips to stage, from the non-held-out pool")
    ap.add_argument("--valid-clips", type=int, default=20,
                    help="validation clips, also from the non-held-out pool and disjoint "
                         "from the training clips")
    ap.add_argument("--frames-per-clip", type=int, default=300,
                    help="0 for all. Caps the file count, which is the binding cost here.")
    ap.add_argument("--background-clips", type=int, default=300)
    ap.add_argument("--background-frames", type=int, default=100)
    ap.add_argument("--background-images-per-clip", type=int, default=2,
                    help="stills lifted from each background video clip to serve as the "
                         "background-IMAGE set; RVM never published theirs and TCB is "
                         "reserved for evaluation")
    ap.add_argument("--partition", default="foreground_partition.json")
    ap.add_argument("--skip-imagematte", action="store_true",
                    help="stage video matting only. The ImageMatte archives here hold the "
                         "TEST set, not RVM's 420-image training set -- see "
                         "extract_imagematte's docstring.")
    ap.add_argument("--plan-only", action="store_true",
                    help="print the file count and exit without extracting")
    args = ap.parse_args()

    vm_tar = os.path.join(args.dataset_root, "Train Dataset", "VideoMatte240K_JPEG_SD.tar")
    bg_train = os.path.join(args.dataset_root, "Train Dataset", "BackgroundVideosTrain.tar")
    bg_valid = os.path.join(args.dataset_root, "Test Dataset", "BackgroundVideosTest.tar")
    im_zip = os.path.join(args.dataset_root, "Train Dataset", "ImageMatte.zip")
    for p in (vm_tar, bg_train, bg_valid, im_zip):
        if not os.path.exists(p):
            raise SystemExit(f"missing archive: {p}")

    # VM240K train ids are 0000..0479; the partition is over ids, not over extracted files.
    all_clips = [f"{i:04d}" for i in range(480)]
    part = build_partition(args.spectrum, all_clips, args.heldout,
                           os.path.join(os.path.dirname(os.path.abspath(args.partition))
                                        or ".", args.partition))

    pool = part["train"]
    train_ids = set(pool[:args.train_clips])
    valid_ids = set(pool[args.train_clips:args.train_clips + args.valid_clips])
    overlap = train_ids & set(part["heldout"]) | valid_ids & set(part["heldout"])
    if overlap:
        raise SystemExit(f"partition violated: {sorted(overlap)} are held out")

    # Train and valid must be disjoint, and the pool must be big enough for both. With
    # --train-clips 360 against a 360-clip pool, train_ids took everything and valid_ids
    # came out EMPTY -- so the valid directory silently kept the 20 clips staged by an
    # earlier, smaller run, all of which were by then inside the training set. Two
    # 20,000-step runs validated on their own training data before this was noticed.
    if train_ids & valid_ids:
        raise SystemExit(f"train and valid overlap: {sorted(train_ids & valid_ids)[:8]}...")
    if len(valid_ids) < args.valid_clips:
        raise SystemExit(
            f"only {len(valid_ids)} validation clips available: --train-clips "
            f"{args.train_clips} leaves {len(pool) - args.train_clips} of a {len(pool)}-clip "
            f"pool, and {args.valid_clips} are needed. Lower --train-clips to "
            f"{len(pool) - args.valid_clips} or fewer.")

    # Stale clips from an earlier run are the mechanism that hid the bug: resumability
    # means nothing is ever removed, so a shrinking split leaves the old one in place. The
    # planned sets above being disjoint is NOT enough -- what the trainer reads is the
    # directories, and a train/ left over from a larger --train-clips still contains this
    # run's validation clips. Check both staged splits, and make the train-side collision
    # fatal, because it is the one that silently puts validation data into training.
    sd = os.path.join(args.out, "VideoMatte240K_JPEG_SD")
    staged = {s: (set(os.listdir(os.path.join(sd, s, "fgr")))
                  if os.path.isdir(os.path.join(sd, s, "fgr")) else set())
              for s in ("train", "valid")}

    leaked = staged["train"] & valid_ids
    if leaked:
        raise SystemExit(
            f"{len(leaked)} of this run's validation clips are already staged under "
            f"train/ ({sorted(leaked)[:8]}...), left behind by an earlier run with a "
            f"larger --train-clips. Delete them from train/fgr and train/pha (or delete "
            f"train/ entirely and re-stage) before continuing, or validation is measured "
            f"on training data.")

    for split, want in (("train", train_ids), ("valid", valid_ids)):
        stale = staged[split] - want
        if stale:
            log(f"[warn] {len(stale)} stale clips in the staged {split} split "
                f"({sorted(stale)[:6]}...). They are NOT in this run's {split} set but "
                f"will still be read from disk; delete them or the split is wrong.")
    log(f"[plan] staging {len(train_ids)} train + {len(valid_ids)} valid foreground clips; "
        f"{len(part['heldout'])} held out and untouched")

    fpc = args.frames_per_clip or 400
    planned = ((len(train_ids) + len(valid_ids)) * fpc * 2
               + args.background_clips * args.background_frames + 162 * args.background_frames
               + 870)
    log(f"[plan] roughly {planned:,} files will be written "
        f"(~{planned * 0.06 / 1024:.1f} GB at SD sizes). Storage here is slow; "
        f"abort now if that is not what you want.")
    if args.plan_only:
        return 0

    vm_root = os.path.join(args.out, "VideoMatte240K_JPEG_SD")
    for split, ids in (("train", train_ids), ("valid", valid_ids)):
        chosen = index_matched_frames(vm_tar, "train", ids, args.frames_per_clip)
        extract_videomatte(vm_tar, "train", chosen, os.path.join(vm_root, split))

    with open(os.path.join(args.misc_dir, "dvm_background_train_clips.txt"),
              encoding="utf-8") as fh:
        dvm_train = [l.strip() for l in fh if l.strip()][:args.background_clips]
    extract_backgrounds(bg_train, "train", set(dvm_train),
                        os.path.join(args.out, "BackgroundVideos", "train"),
                        args.background_frames)
    extract_backgrounds(bg_valid, "test", set(),
                        os.path.join(args.out, "BackgroundVideos", "valid"),
                        args.background_frames)

    for split in ("train", "valid"):
        make_background_images(os.path.join(args.out, "BackgroundVideos", split),
                               os.path.join(args.out, "Backgrounds", split),
                               args.background_images_per_clip)

    if args.skip_imagematte:
        log("[skip] ImageMatte not staged (--skip-imagematte)")
    else:
        extract_imagematte(im_zip, os.path.join(args.out, "ImageMatte"), args.misc_dir)

    log(f"\n[ok] staged under {args.out}")
    log("TCB was NOT staged: it supplies the evaluation spectrum's backgrounds and is "
        "reserved for evaluation.")
    log(f"Partition recorded in {args.partition}; the trainer must read it and refuse to "
        f"train on anything in `heldout`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
