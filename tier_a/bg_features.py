"""The background-shift statistic: image features, W1 distance, and the colour/clutter mix.

Split out of `grade_backgrounds.py` so the statistic can be imported and tested on its own,
and so `validate_spectrum.py` can relate measured degradation back to the same distance
function rather than re-deriving it.

WHAT THE STATISTIC IS
    Per image: RGB marginal histograms plus a gradient-magnitude histogram (clutter),
    computed after resizing to a fixed short side.

    Per category: aggregate those histograms and take the 1-D Wasserstein-1 distance to a
    reference aggregate. W1 on a histogram is the L1 distance between CDFs, so it needs no
    SciPy and stays interpretable in bin units. Colour (the mean of R, G, B) and clutter
    each carry half the total.

TWO CORRECTIONS FROM THE 2026-09-23 RUN
    That run produced an axis 97.4% driven by colour, with clutter contributing 2.6%:

    1. Gradient magnitude was binned linearly over [0, 255]. Almost all gradient mass sits
       below ~20, so ~29 of 32 bins were empty and every category's CDF looked alike. It is
       now binned on log1p, which spreads the populated range and handles grad = 0 without
       a special case.
    2. The distance was a flat mean over {R, G, B, grad}, which hands colour 75% of the
       weight by construction regardless of how well the clutter histogram behaves. Colour
       and clutter are now weighted 50/50.

    `grade_backgrounds.py` prints the per-channel mass share on every run, so a collapsed
    channel shows up immediately instead of on inspection.
"""

from __future__ import annotations

import io
from typing import Dict, Tuple

import numpy as np
from PIL import Image

# Four marginals: R, G, B, and gradient magnitude. Kept coarse on purpose -- 32 bins is
# enough to separate these categories and keeps the per-image cost trivial.
CHANNELS = ("R", "G", "B", "grad")
N_BINS = 32
SHORT_SIDE = 256

# See correction 1 above. GRAD_MAX is the log1p of the clip ceiling, so the bin edges are
# fixed across images and histograms stay comparable.
GRAD_BINNING = "log1p"
GRAD_MAX = float(np.log1p(255.0))

# See correction 2 above.
W_COLOUR = 0.5
W_CLUTTER = 0.5


def image_features(img: Image.Image) -> np.ndarray:
    """Return a (4, N_BINS) array of normalised histograms for one image.

    Resizing to a fixed short side first is not a speed optimisation: gradient magnitude
    is resolution-dependent, so without it the clutter channel would rank categories
    partly by image size.
    """
    img = img.convert("RGB")
    w, h = img.size
    scale = SHORT_SIDE / min(w, h)
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BILINEAR)

    arr = np.asarray(img, dtype=np.float32)
    gray = arr.mean(axis=2)
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy)

    feats = np.empty((4, N_BINS), dtype=np.float64)
    for i in range(3):
        feats[i], _ = np.histogram(arr[:, :, i], bins=N_BINS, range=(0.0, 255.0),
                                   density=False)
    # Clip then log1p: clipping fixes the bin edges across images so the histograms stay
    # comparable, and the log is what stops the whole distribution collapsing into bin 0.
    feats[3], _ = np.histogram(np.log1p(np.clip(grad, 0.0, 255.0)),
                               bins=N_BINS, range=(0.0, GRAD_MAX))

    sums = feats.sum(axis=1, keepdims=True)
    sums[sums == 0] = 1.0
    return feats / sums


def wasserstein1(p: np.ndarray, q: np.ndarray) -> float:
    """1-D Wasserstein-1 distance between two normalised histograms, in bin units.

    For equally spaced bins this is the L1 distance between the CDFs. Reported in bins
    rather than normalised to [0, 1] so the numbers stay readable against N_BINS.
    """
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).sum())


def load_features(data: bytes) -> np.ndarray | None:
    """Decode image bytes to features, returning None for anything unreadable.

    Returning None rather than raising is deliberate: one corrupt JPEG must not abort a
    scan of several hundred images.
    """
    try:
        with Image.open(io.BytesIO(data)) as img:
            return image_features(img)
    except Exception:          # noqa: BLE001 - see docstring
        return None


def distance(cat: np.ndarray, ref: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Weighted W1 between two feature sets, plus the per-channel breakdown.

    Returns (total, per_channel). `per_channel` carries the four raw channel distances
    plus `_colour_mean`, the R/G/B average that enters the weighted total -- reported so
    the colour and clutter halves can be read separately without recomputing them.
    """
    c = cat.mean(axis=0)
    r = ref.mean(axis=0)
    per = {name: wasserstein1(c[i], r[i]) for i, name in enumerate(CHANNELS)}
    colour = float(np.mean([per["R"], per["G"], per["B"]]))
    total = W_COLOUR * colour + W_CLUTTER * per["grad"]
    per["_colour_mean"] = colour
    return float(total), per


def channel_mass_share(per_channel_list) -> Dict[str, float]:
    """Percentage of RAW (pre-weighting) distance mass carried by each channel.

    The diagnostic that caught the degenerate clutter histogram: a channel near 0% means
    its histogram has collapsed and the axis is not measuring what it claims to.

    This is deliberately pre-weighting, because a collapsed histogram is a property of the
    feature rather than of the mix. For how much each half actually moves the axis, use
    `clutter_influence` -- on the 2026-09-23 repaired run the two read 15.6% and 37.0%
    respectively, and quoting the first as the clutter contribution understates it by 2.4x.
    """
    mass = {k: float(sum(p[k] for p in per_channel_list)) for k in CHANNELS}
    total = sum(mass.values()) or 1.0
    return {k: 100.0 * v / total for k, v in mass.items()}


def clutter_influence(per_channel_list) -> Tuple[float, float, float]:
    """Clutter's share of the WEIGHTED distance, as (mean, min, max) percentages.

    `W_CLUTTER * grad / total` per category. This is what the clutter half actually
    contributes to the axis, as opposed to the raw histogram mass above.
    """
    shares = []
    for p in per_channel_list:
        total = W_COLOUR * p["_colour_mean"] + W_CLUTTER * p["grad"]
        if total > 0:
            shares.append(100.0 * W_CLUTTER * p["grad"] / total)
    if not shares:
        return 0.0, 0.0, 0.0
    return float(np.mean(shares)), float(min(shares)), float(max(shares))
