"""PLAN S, S2.4: two measurements on existing Tier-A blur clips and predictions (no inference).

(i)  TASK-1 APPROXIMATION ERROR. Task 1 scores against b*alpha, the blurred alpha. Under
     whole-frame blur, b*I = b*(alpha F) + b*((1-alpha) B), which equals a composite with alpha
     b*alpha only where F and B are constant over the kernel. For every L1-L4 clip we take the
     clean F, B and alpha of its source clip, form I = alpha F + (1-alpha) B in float, blur it
     with the clip's own kernel, and find per pixel the alpha that best explains the blurred frame
     given the blurred F and B (least squares over RGB; F is first extended from foreground
     pixels across the boundary, since the foreground frames hold arbitrary colour where alpha = 0):
         a_eff = <bI - bB, bF - bB> / ||bF - bB||^2      where ||bF - bB|| >= TAU, else b*alpha.
     We report mean |a_eff - b*alpha| and |a_eff - alpha| x 1e3 over all pixels (the MAD scale),
     next to the Task-2 penalty mean |alpha - b*alpha| x 1e3. At L0 (no blur) the same estimate
     gives the estimator's own floor: F is not constant across a boundary, so even an unblurred
     frame is not explained exactly by alpha with the extended colour. The same is done in LINEAR LIGHT: F, B decoded from
     sRGB, composited and blurred in linear light, a_eff solved in linear light.
(ii) EDGE SHARPNESS. Horizontal gradient energy mean((d alpha/dx)^2) inside the boundary band
     (pixels where the sharp or blurred truth is in (0.01, 0.99), widened by 2 px horizontally),
     for the predictions of several models and for the sharp and blurred truths. Sharpness index
         s = (E_pred - E_blurred_truth) / (E_sharp_truth - E_blurred_truth)
     per level: s = 0 is as soft as the blurred alpha (Task 1's truth), s = 1 as sharp as the
     sharp alpha (Task 2's truth). Box blur keeps the total variation of a monotone edge, so the
     squared gradient (not |gradient|) is used.

Frames 10, 20, ..., 90 of each clip (the first 10 are warm-up, as in scoring).
Writes s24_results.json and s24_summary.txt next to this script (or --out).
Run (laptop VM), one level per call to stay short:
    for L in 0 1 2 3 4; do python3 s24_measure.py --root "$HOME/mnt/Dataset" --levels $L; done
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES = list(range(10, 100, 10))
TAU = 0.1
PRED = {"RVM MobileNetV3": "blur_pred_q_corr_stock", "GRU-TTT (stock MNv3)": "blur_pred_q_corr_arm2",
        "RVM ResNet-50": "blur_pred_q_r50_stock", "GRU-TTT (stock R50)": "blur_pred_q_r50_arm2",
        "VMFormer": "blur_pred_vmformer", "BGMv2": "blur_pred_bgmv2",
        "MatAnyone": "blur_pred_matanyone_t50", "MODNet": "blur_pred_modnet"}


class Tee:
    def __init__(self, path):
        self.out, self.f = sys.stdout, open(path, "w", encoding="utf-8")

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def blur_kernel(length: float) -> np.ndarray:
    """Copy of apply_capture_shift._blur_kernel (antialiased fractional box)."""
    half = length / 2.0
    reach = int(np.ceil(half - 0.5))
    taps = np.arange(-reach, reach + 1, dtype=np.float64)
    w = np.clip(np.minimum(taps + 0.5, half) - np.maximum(taps - 0.5, -half), 0.0, None)
    return w / w.sum()


def hblur(a: np.ndarray, length: float) -> np.ndarray:
    """Copy of apply_capture_shift._motion_blur, for 2-D or 3-D float arrays."""
    if length is None or length <= 1.0:
        return a.astype(np.float64)
    w = blur_kernel(float(length))
    r = len(w) // 2
    pad = ((0, 0), (r, r)) + (((0, 0),) if a.ndim == 3 else ())
    p = np.pad(a.astype(np.float64), pad, mode="edge")
    out = np.zeros(a.shape, dtype=np.float64)
    for i, wt in enumerate(w):
        if wt:
            out += wt * p[:, i:i + a.shape[1]]
    return out


def to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def read(path, color=False):
    im = cv2.imread(path, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(path)
    if color:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im.astype(np.float64) / 255.0


def extend_fg(F, al, width: int = 9):
    """Foreground colour near the boundary, from foreground pixels only.

    VideoMatte240K foreground frames hold arbitrary colour where alpha = 0 (the composite never
    uses it), so blurring F directly mixes that colour in. Here each pixel with alpha < 0.99 takes
    the alpha-weighted mean colour of a horizontal window (the blur is horizontal); pixels with no
    foreground in reach keep F, where it has no weight in the composite anyway."""
    k = np.ones((1, width), np.float64)
    w = cv2.filter2D(al, -1, k, borderType=cv2.BORDER_REPLICATE)
    num = np.stack([cv2.filter2D(al * F[..., c], -1, k, borderType=cv2.BORDER_REPLICATE)
                    for c in range(3)], -1)
    ext = np.where(w[..., None] > 1e-3, num / np.maximum(w, 1e-3)[..., None], F)
    return np.where((al >= 0.99)[..., None], F, ext)


def a_eff(bI, bF, bB, fallback):
    d = bF - bB
    n2 = (d * d).sum(-1)
    a = ((bI - bB) * d).sum(-1) / np.maximum(n2, 1e-12)
    ok = n2 >= TAU * TAU
    return np.where(ok, np.clip(a, 0.0, 1.0), fallback), ok


def gx2(a):
    return np.diff(a, axis=1) ** 2


def band(sharp, blurred):
    m = ((sharp > 0.01) & (sharp < 0.99)) | ((blurred > 0.01) & (blurred < 0.99))
    m = cv2.dilate(m.astype(np.uint8), np.ones((1, 5), np.uint8)) > 0
    return m[:, 1:] & m[:, :-1]


def measure_level(root: str, level: int) -> dict:
    cap = os.path.join(root, "tier_a_capture")
    with open(os.path.join(cap, "blur", "manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    sub, truth = man["subset"], os.path.join(root, "tier_a_sd", man["subset"])
    approx, energy, count, missing = defaultdict(list), defaultdict(float), 0, defaultdict(int)
    for c in man["clips"]:
        if c["level"] != level:
            continue
        L, src = c["param"], c["source_clip"]
        for f in FRAMES:
            name = f"{f:04d}.png"
            al = read(os.path.join(truth, src, "pha", name))
            ba = hblur(al, L)
            if True:   # L0 too: the estimator's own floor, with no blur
                F = read(os.path.join(truth, src, "fgr", name), True)
                B = read(os.path.join(truth, src, "bgr", name), True)
                I = al[..., None] * F + (1 - al[..., None]) * B      # the frame, as composited
                Fx = extend_fg(F, al)                                   # local foreground colour
                e, ok = a_eff(hblur(I, L), hblur(Fx, L), hblur(B, L), ba)
                approx["srgb"].append(np.abs(e - ba).mean() * 1e3)
                approx["srgb_vs_sharp"].append(np.abs(e - al).mean() * 1e3)
                approx["valid_share"].append(ok.mean())
                Fl, Bl, Fxl = to_lin(F), to_lin(B), to_lin(Fx)
                Il = al[..., None] * Fl + (1 - al[..., None]) * Bl
                el, _ = a_eff(hblur(Il, L), hblur(Fxl, L), hblur(Bl, L), ba)
                approx["linear"].append(np.abs(el - ba).mean() * 1e3)
                approx["linear_vs_sharp"].append(np.abs(el - al).mean() * 1e3)
                approx["task2_penalty"].append(np.abs(al - ba).mean() * 1e3)
            m = band(al, ba)
            energy["sharp truth"] += gx2(al)[m].sum()
            energy["blurred truth"] += gx2(ba)[m].sum()
            count += int(m.sum())
            for who, d in PRED.items():
                p = os.path.join(cap, d, sub, c["clip"], "pha", name)
                if not os.path.exists(p):
                    missing[who] += 1
                    continue
                energy[who] += gx2(read(p))[m].sum()
    return {"approx": {k: float(np.mean(v)) for k, v in approx.items()},
            "energy_sum": dict(energy), "band_pixels": count, "missing": dict(missing)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="Dataset folder")
    ap.add_argument("--levels", default="", help="e.g. 0,1: measure these levels now (one call"
                    " per level keeps each run short); the summary uses every level measured so far")
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    for lv in [int(x) for x in a.levels.split(",") if x.strip()]:
        with open(os.path.join(a.out, f"s24_part_L{lv}.json"), "w", encoding="utf-8") as fh:
            json.dump(measure_level(a.root, lv), fh)
    sys.stdout = Tee(os.path.join(a.out, "s24_summary.txt"))
    parts = {}
    for lv in range(5):
        fn = os.path.join(a.out, f"s24_part_L{lv}.json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as fh:
                parts[lv] = json.load(fh)
    print(f"S2.4 measurements; levels measured: {sorted(parts)}; frames {FRAMES}; tau {TAU}")
    res = {"frames": FRAMES, "tau": TAU, "approx": {}, "sharpness": {}, "missing": {}}
    print("(i) Task-1 approximation error, mean |a_eff - b*alpha| x1e3 (MAD scale), Tier A blur")
    print("  level | vs b*alpha: sRGB, linear | vs sharp alpha: sRGB, linear | Task-2 penalty"
          " |alpha - b*alpha| | valid pixel share")
    for lv, P in parts.items():
        r = P["approx"]
        res["missing"][lv] = P["missing"]
        if not r:
            continue
        res["approx"][lv] = r
        print(f"  L{lv}    | {r['srgb']:.3f}, {r['linear']:.3f}            | {r['srgb_vs_sharp']:.3f},"
              f" {r['linear_vs_sharp']:.3f}                | {r['task2_penalty']:.3f}"
              f"                            | {r['valid_share']:.3f}")
    print("\n(ii) edge sharpness: band gradient energy (x1e3 per band pixel) and index s")
    for lv, P in parts.items():
        E = {k: v / max(P["band_pixels"], 1) * 1e3 for k, v in P["energy_sum"].items()}
        es, eb = E["sharp truth"], E["blurred truth"]
        s = {k: (v - eb) / (es - eb) if lv > 0 and es != eb else None for k, v in E.items()}
        res["sharpness"][lv] = {"energy": E, "index": s, "band_pixels": P["band_pixels"]}
        print(f"  L{lv}: sharp {es:.3f} blurred {eb:.3f}")
        for who in PRED:
            if who in E:
                si = "" if s[who] is None else f"  s = {s[who]:+.2f}"
                print(f"      {who:22s} {E[who]:.3f}{si}")
    print(f"\nmissing prediction frames per level: {res['missing']}")
    with open(os.path.join(a.out, "s24_results.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("wrote s24_results.json")


if __name__ == "__main__":
    main()
