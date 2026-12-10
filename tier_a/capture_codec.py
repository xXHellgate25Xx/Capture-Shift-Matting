"""H.264 round trip for the capture-shift ladders (PLAN S3.3, tasks.md 2026-12-03).

WHY A SEPARATE MODULE
    apply_capture_shift.degrade() works frame by frame, which is right for blur, noise and JPEG
    but cannot express a video codec: H.264 predicts frames from other frames, so its artefacts
    (flicker, drifting blocks, quality that changes with the group of pictures) only exist when
    the clip is encoded as a sequence. write_degraded_clip() calls h264_roundtrip() for the
    condition "h264"; everything else in the ladder pipeline (calibration, manifests, truth)
    is unchanged.

WHAT IT DOES
    The clip's composite PNGs (or the subset `names`, in order) are encoded with ffmpeg/libx264
    at a constant rate factor (CRF; higher = stronger compression), at the pixel format the
    caller gives (yuv420p = what consumer encoders deliver; yuv444p for the calibrated ladder,
    PLAN S3.3 addendum 2026-12-04), preset medium, default GOP, 30 fps, then decoded back to
    RGB PNGs under the original file names. RGB <-> YUV uses BT.709 limited range explicitly in
    both directions, so the only change is the codec's. ffmpeg comes from $FFMPEG or PATH.

SELF-TEST (run once before calibration; writes capture_codec_selftest.txt next to --out)
    python capture_codec.py --selftest <a clip's com folder> --out <work dir>
    1. lossless (libx264 -qp 0, yuv444p): mean PSNR must be >= 40 dB. A wrong colour matrix or
       frame order gives ~20-30 dB, so this checks the pipeline, not the codec.
    2. CRF 23 and 35 at yuv420p: PSNR must fall with CRF.
    3. CRF 23 at yuv444p: PSNR must be above CRF 23 at yuv420p.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
COLOR = "out_color_matrix=bt709:out_range=tv"
DECOLOR = "in_color_matrix=bt709:in_range=tv"
TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv"]


def ffmpeg_version() -> str:
    r = subprocess.run([FFMPEG, "-version"], capture_output=True, text=True, check=True)
    return r.stdout.splitlines()[0].strip()


def _run(cmd) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")


def h264_roundtrip(src_com: str, dst_com: str, crf, names=None, fps: int = 30,
                   pix_fmt: str = "yuv420p", lossless: bool = False) -> None:
    """Encode the frames of src_com with libx264 and write the decoded frames to dst_com."""
    names = sorted(names) if names is not None else sorted(os.listdir(src_com))
    os.makedirs(dst_com, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="h264_") as tmp:
        ind, outd = os.path.join(tmp, "in"), os.path.join(tmp, "out")
        os.makedirs(ind)
        os.makedirs(outd)
        for i, n in enumerate(names):
            shutil.copyfile(os.path.join(src_com, n), os.path.join(ind, f"{i:05d}.png"))
        video = os.path.join(tmp, "clip.mp4")
        rate = ["-qp", "0"] if lossless else ["-crf", str(int(crf))]
        _run([FFMPEG, "-v", "error", "-y", "-framerate", str(fps), "-i",
              os.path.join(ind, "%05d.png"), "-vf", f"scale={COLOR}", "-c:v", "libx264",
              "-preset", "medium", *rate, "-pix_fmt", pix_fmt, *TAGS, video])
        dec = [FFMPEG, "-v", "error", "-y", "-i", video, "-vf", f"scale={DECOLOR}",
               "-pix_fmt", "rgb24"]
        try:                                   # ffmpeg >= 5.1; older builds only know -vsync
            _run(dec + ["-fps_mode", "passthrough", os.path.join(outd, "%05d.png")])
        except RuntimeError as e:
            if "fps_mode" not in str(e):
                raise
            _run(dec + ["-vsync", "0", os.path.join(outd, "%05d.png")])
        got = sorted(os.listdir(outd))
        if len(got) != len(names):
            raise RuntimeError(f"decoded {len(got)} frames, expected {len(names)} ({src_com})")
        for g, n in zip(got, names):
            shutil.move(os.path.join(outd, g), os.path.join(dst_com, n))


def psnr(a_dir: str, b_dir: str, names) -> float:
    vals = []
    for n in names:
        a = np.asarray(Image.open(os.path.join(a_dir, n)).convert("RGB"), dtype=np.float64)
        b = np.asarray(Image.open(os.path.join(b_dir, n)).convert("RGB"), dtype=np.float64)
        mse = np.mean((a - b) ** 2)
        vals.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
    return float(np.mean(vals))


def selftest(com: str, out: str) -> int:
    os.makedirs(out, exist_ok=True)
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)

    names = sorted(os.listdir(com))[:30]
    say(f"capture_codec self-test on {com} ({len(names)} frames); {ffmpeg_version()}")
    ok = True
    work = os.path.join(out, "codec_selftest")
    h264_roundtrip(com, os.path.join(work, "lossless"), 0, names, pix_fmt="yuv444p", lossless=True)
    p0 = psnr(com, os.path.join(work, "lossless"), names)
    say(f"  lossless (qp 0, yuv444p): PSNR {p0:.2f} dB  -> {'OK' if p0 >= 40 else 'FAIL (< 40 dB)'}")
    ok &= p0 >= 40
    prev = None
    for crf in (23, 35):
        h264_roundtrip(com, os.path.join(work, f"crf{crf}"), crf, names)
        p = psnr(com, os.path.join(work, f"crf{crf}"), names)
        say(f"  CRF {crf} (yuv420p): PSNR {p:.2f} dB")
        if prev is not None and not p < prev:
            say("  FAIL: PSNR does not fall with CRF")
            ok = False
        prev = p
        if crf == 23:
            p420 = p
    h264_roundtrip(com, os.path.join(work, "crf23_444"), 23, names, pix_fmt="yuv444p")
    p444 = psnr(com, os.path.join(work, "crf23_444"), names)
    verdict = "OK" if p444 > p420 else "FAIL (not above yuv420p)"
    say(f"  CRF 23 (yuv444p): PSNR {p444:.2f} dB  -> {verdict}")
    ok &= p444 > p420
    say("SELF-TEST " + ("PASSED" if ok else "FAILED"))
    with open(os.path.join(out, "capture_codec_selftest.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", required=True, help="a clip's com folder")
    ap.add_argument("--out", required=True, help="work dir; the summary file goes here")
    a = ap.parse_args()
    return selftest(a.selftest, a.out)


if __name__ == "__main__":
    sys.exit(main())
