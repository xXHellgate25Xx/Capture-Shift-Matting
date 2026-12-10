"""PLAN S3.3b (tasks.md 2026-12-10): turn the author's three webcam clips into a benchmark-shaped tree,
so the validated runners (run_stock_models, run_arms, modnet_part2) run on them unchanged.

WHAT IT WRITES (all under --root, default D:/Bach_Khoa/Thac_si/Dataset)
    webcam_spectrum/videomatte_static/<clip>/com/NNNN.png   frames with the person, 512x288
    webcam_spectrum/manifest.json                           condition "webcam", levels 0 and 1
    webcam_truth/videomatte_static/<source>/bgr/0000.png    the clean plate (median of empty frames)
    webcam_truth/videomatte_static/<source>/pha/NNNN.png    ZEROS: a placeholder, there is no ground truth
    webcam_prepare_summary.txt
There is NO ground truth: every score the runners print against the zero alpha is meaningless and is
never reported. Each clip appears twice, as level 0 and level 1 with identical frames, only so that the
runners' per-level analysis (which pairs L0 with the top level) has two levels to work with; the figure
uses level 0.

DECODING: ffmpeg, full-range BT.709 (the files are yuvj420p), area-scaled to 512x288 (the benchmark's
resolution; 1920x1080 is exactly 16:9). Audio is ignored.

WINDOWS (seconds, from the luma trace of a wall patch and the contact sheets, 2026-12-10):
    person segment = [0, PERSON_END), cut to a multiple of 20 frames (VMFormer's window); plate = median of the frames in PLATE. In clips 1-2 the camera's auto
    exposure halves the wall's brightness ~0.5 s after the person leaves, so the plate uses the empty
    frames BEFORE that jump. The script reports the plate's wall luma next to the person segment's.

Run: python webcam_prepare.py [--root D:/.../Dataset]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
W, H = 512, 288
CLIPS = [  # source name, person segment end (s), plate window (s)
    ("webcam_01_normal", 13.0, (13.25, 13.60)),
    ("webcam_02_motion", 13.4, (13.60, 13.88)),
    ("webcam_03_lowlight", 10.8, (12.00, 15.50)),
]
VMF_WINDOW = 20                             # run_stock_models' VMFormer needs a multiple of 20 frames
WALL = (slice(80, 150), slice(3, 56))       # rows, cols of the wall patch at 512x288 (never occluded)


def log(s, fh):
    print(s, flush=True)
    fh.write(s + "\n")


def decode(mp4: str, out_dir: str):
    """All frames as 512x288 RGB PNGs, plus each frame's timestamp (s)."""
    vf = f"scale={W}:{H}:flags=area:in_range=full:in_color_matrix=bt709,format=rgb24"
    base = [FFMPEG, "-v", "error", "-y", "-i", mp4, "-an", "-vf", vf]
    out = os.path.join(out_dir, "%05d.png")
    r = subprocess.run(base + ["-fps_mode", "passthrough", out], capture_output=True, text=True)
    if r.returncode != 0 and "fps_mode" in r.stderr:      # ffmpeg < 5.1 only knows -vsync
        r = subprocess.run(base + ["-vsync", "0", out], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                         "frame=best_effort_timestamp_time", "-of", "csv=p=0", mp4],
                        capture_output=True, text=True, check=True)
    ts = [float(x.split(",")[0]) for x in pr.stdout.split() if x.strip()]
    frames = sorted(os.listdir(out_dir))
    if len(ts) != len(frames):
        raise RuntimeError(f"{mp4}: {len(frames)} frames decoded, {len(ts)} timestamps")
    t0 = ts[0]
    return frames, [t - t0 for t in ts]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"D:\Bach_Khoa\Thac_si\Dataset")
    a = ap.parse_args()
    src_dir = os.path.join(a.root, "webcam")
    spec = os.path.join(a.root, "webcam_spectrum")
    truth = os.path.join(a.root, "webcam_truth")
    for d in (spec, truth):
        shutil.rmtree(d, ignore_errors=True)
    fh = open(os.path.join(a.root, "webcam_prepare_summary.txt"), "w", encoding="utf-8")
    manifest = []
    for k, (name, end, (p0, p1)) in enumerate(CLIPS):
        with tempfile.TemporaryDirectory(prefix="webcam_") as tmp:
            frames, ts = decode(os.path.join(src_dir, name + ".mp4"), tmp)
            person = [f for f, t in zip(frames, ts) if t < end]
            person = person[:len(person) // VMF_WINDOW * VMF_WINDOW]   # VMFormer: whole 20-frame windows
            plate_f = [f for f, t in zip(frames, ts) if p0 <= t <= p1]
            imgs = [np.asarray(Image.open(os.path.join(tmp, f)), dtype=np.float32) for f in plate_f]
            plate = np.median(np.stack(imgs), axis=0)
            spread = max(float(np.abs(i - plate).mean()) for i in imgs)
            tdir = os.path.join(truth, "videomatte_static", name)
            os.makedirs(os.path.join(tdir, "bgr"))
            os.makedirs(os.path.join(tdir, "pha"))
            Image.fromarray(np.clip(plate + 0.5, 0, 255).astype(np.uint8)).save(
                os.path.join(tdir, "bgr", "0000.png"))
            zero = Image.fromarray(np.zeros((H, W), np.uint8))
            luma = []
            for lv in (0, 1):
                cid = f"{lv * len(CLIPS) + k:04d}"
                cdir = os.path.join(spec, "videomatte_static", cid, "com")
                os.makedirs(cdir)
                for i, f in enumerate(person):
                    shutil.copyfile(os.path.join(tmp, f), os.path.join(cdir, f"{i:04d}.png"))
                    if lv == 0:
                        zero.save(os.path.join(tdir, "pha", f"{i:04d}.png"))
                        im = np.asarray(Image.open(os.path.join(tmp, f)).convert("L"), np.float32)
                        luma.append(float(im[WALL].mean()))
                manifest.append({"clip": cid, "level": lv, "condition": "webcam", "param": None,
                                 "target_degradation": None, "source_clip": name,
                                 "foreground_clip": name, "background_category": "webcam"})
            pl = float(np.asarray(Image.fromarray(plate.astype(np.uint8)).convert("L"), np.float32)[WALL].mean())
            fps = (len(frames) - 1) / ts[-1] if ts[-1] > 0 else float("nan")
            log(f"{name}: {len(frames)} frames, {fps:.2f} fps; person segment {len(person)} frames "
                f"(t < {end} s); plate = median of {len(plate_f)} frames in [{p0}, {p1}] s, max mean "
                f"|frame - plate| {spread:.2f}/255; wall luma: plate {pl:.1f}, person segment "
                f"{np.min(luma):.1f}-{np.max(luma):.1f} (median {np.median(luma):.1f})", fh)
    with open(os.path.join(spec, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"subset": "videomatte_static", "condition": "webcam",
                   "truth_root": os.path.abspath(truth), "clips": manifest,
                   "note": "no ground truth; pha are zero placeholders; L1 duplicates L0"}, f, indent=2)
    log(f"[ok] {len(manifest)} clip-variants -> {spec}; truth placeholders + plates -> {truth}", fh)
    fh.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
