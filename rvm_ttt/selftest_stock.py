"""Selftests for the part I stock adapters added by PLAN L (tasks.md 2026-11-22).

Run from the RVM-TTT folder:  python rvm_ttt\\selftest_stock.py
Repos and weights are read from the sibling folders of RVM-TTT (D:\\Bach_Khoa\\Thac_si\\...).

  (u1) VMFormer builds from inference_vm's own parser, the checkpoint loads strictly
       (0 missing, 0 unexpected keys), and one 20-frame window gives 20 mattes of 288x512 in
       [0, 1], identical on a second run.
  (u2) BGMv2 MattingBase: the only unused checkpoint keys are refiner.*; src = the background
       plate gives pha ~ 0 (mean < 0.01); 288x512 in [0, 1]; deterministic.
  (u3) MatAnyone with the oracle frame-0 mask: 20 mattes; the first scored frame's matte
       (>= 0.5) has IoU > 0.9 with the oracle mask; a second run differs by <= 1 grey level.
  (u4) PLAN M: modnet_part2.prepare_training("decoder") + 3 of MODNet's own supervised steps:
       no backbone parameter and no BatchNorm buffer moves, every BN stays in eval, and
       decoder parameters do move.
  (u5) PLAN O, CPU only: on a real composite at the jpeg ladder's L1 quality (93), jpeg420
       differs from jpeg and its chroma (Cb, Cr) error is larger, while luma error is similar.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import traceback

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
THAC_SI = os.path.dirname(REPO)
sys.path.insert(0, os.path.join(REPO, "tier_a"))
sys.path.insert(0, REPO)

import run_stock_models as rsm                                   # noqa: E402

DATA = os.path.join(THAC_SI, "Dataset")
LADDER = os.path.join(DATA, "tier_a_capture", "blur", "videomatte_static")
TRUTH = os.path.join(DATA, "tier_a_sd", "videomatte_static")
CLIP, SOURCE = "0000", "0006"                     # Tier A blur clip-variant 0000 = L0 of 0006
PASS, FAIL = [], []


def check(name):
    def deco(fn):
        try:
            fn()
            PASS.append(name)
            print(f"  [pass] {name}")
        except Exception as exc:  # noqa: BLE001
            FAIL.append((name, exc))
            print(f"  [FAIL] {name}: {exc}")
            traceback.print_exc()
        return fn
    return deco


def first_frames(n: int) -> str:
    d = tempfile.mkdtemp(prefix="stock_u_")
    src = os.path.join(LADDER, CLIP, "com")
    for name in sorted(os.listdir(src))[:n]:
        shutil.copyfile(os.path.join(src, name), os.path.join(d, name))
    return d


def mattes(d: str) -> np.ndarray:
    return np.stack([cv2.imread(os.path.join(d, n), cv2.IMREAD_GRAYSCALE)
                     for n in sorted(os.listdir(d))])


def twice(adapter, com: str):
    outs = []
    for _ in range(2):
        out = tempfile.mkdtemp(prefix="stock_o_")
        adapter.run_clip(com, out)
        outs.append(mattes(out))
        shutil.rmtree(out)
    return outs


@check("(u1) VMFormer: strict load, 20 mattes 288x512 in [0, 1] per window, deterministic")
def _():
    ad = rsm.VMFormerAdapter(os.path.join(THAC_SI, "VMFormer"),
                             os.path.join(THAC_SI, "VMFormer", "pretrained",
                                          "512x288_mv3_vmformer.pth"))
    assert not ad.load.missing_keys and not ad.load.unexpected_keys, ad.load
    com = first_frames(20)
    a, b = twice(ad, com)
    shutil.rmtree(com)
    print(f"       {a.shape[0]} mattes {a.shape[1:]}, mean alpha {a.mean() / 255:.3f}; "
          f"max|run1 - run2| {np.abs(a.astype(int) - b).max()}")
    assert a.shape == (20, 288, 512), a.shape
    assert np.array_equal(a, b)
    assert 0.02 < a.mean() / 255 < 0.98                         # neither all 0 nor all 1


@check("(u2) BGMv2 MattingBase: only refiner.* unused; src = plate -> pha ~ 0; deterministic")
def _():
    ad = rsm.BGMv2Adapter(os.path.join(THAC_SI, "BackgroundMattingV2"),
                          os.path.join(THAC_SI, "BackgroundMattingV2", "pretrained",
                                       "pytorch_mobilenetv2.pth"))
    assert ad.unused and all(k.startswith("refiner.") for k in ad.unused)
    ad.prepare("blur", None, os.path.join(TRUTH, SOURCE))
    import torch
    with torch.no_grad():
        empty = float(ad.net(ad.plate, ad.plate)[0].mean())
    com = first_frames(5)
    a, b = twice(ad, com)
    shutil.rmtree(com)
    print(f"       {len(ad.unused)} refiner keys unused; src = plate: mean pha {empty:.4f}; "
          f"real frames mean alpha {a.mean() / 255:.3f}")
    assert empty < 0.01, empty
    assert a.shape == (5, 288, 512) and np.array_equal(a, b)
    assert 0.02 < a.mean() / 255 < 0.98


@check("(u3) MatAnyone: oracle-mask IoU > 0.9 on the first scored frame; repeatable")
def _():
    ad = rsm.MatAnyoneAdapter(os.path.join(THAC_SI, "MatAnyone"),
                              os.path.join(THAC_SI, "MatAnyone", "pretrained_models",
                                           "matanyone.pth"))
    ad.prepare("blur", None, os.path.join(TRUTH, SOURCE))
    com = first_frames(20)
    a, b = twice(ad, com)
    shutil.rmtree(com)
    oracle, pred = ad.mask > 0, a[0] >= 128
    iou = (oracle & pred).sum() / max(1, (oracle | pred).sum())
    diff = np.abs(a.astype(int) - b).max()
    print(f"       {a.shape[0]} mattes {a.shape[1:]}; IoU vs oracle {iou:.3f}; "
          f"max|run1 - run2| {diff}")
    assert a.shape == (20, 288, 512), a.shape
    assert iou > 0.9 and diff <= 1


@check("(u4) FT0-MODNet decoder mode: backbone and BN statistics fixed, decoder moves")
def _():
    import argparse
    import torch
    import modnet_part2 as mp
    mdir = os.path.join(THAC_SI, "MODNet")
    R = mp.Runner(argparse.Namespace(
        modnet_repo=mdir, seed=0,
        base=os.path.join(mdir, "pretrained", "modnet_webcam_portrait_matting.ckpt")))
    net = R.ad.net
    bb = {k: v.clone() for k, v in net.backbone.state_dict().items()}
    bufs = {k: v.clone() for k, v in net.named_buffers()}
    params = {k: v.clone() for k, v in net.named_parameters()}
    opt = mp.prepare_training(R, "decoder", 1e-4)
    g = torch.Generator().manual_seed(0)
    img = torch.rand(1, 3, 512, 896, generator=g).mul(2).sub(1).cuda()
    yy, xx = torch.meshgrid(torch.arange(512), torch.arange(896), indexing="ij")
    alpha = (((yy - 256) / 200.0) ** 2 + ((xx - 448) / 150.0) ** 2 < 1).float()[None, None].cuda()
    for _ in range(3):
        R.sup_iter(R.dp, opt, img, mp.trimap_of(alpha), alpha)
    bb_moved = sum(not torch.equal(v, net.backbone.state_dict()[k]) for k, v in bb.items())
    buf_moved = sum(not torch.equal(v, dict(net.named_buffers())[k]) for k, v in bufs.items())
    now = dict(net.named_parameters())
    dec_moved = sum(not torch.equal(v, now[k]) for k, v in params.items()
                    if not k.startswith("backbone."))
    bn_train = sum(m.training for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d))
    n_opt = sum(p.numel() for gr in opt.param_groups for p in gr["params"])
    print(f"       optimiser {n_opt:,} parameters; backbone tensors moved {bb_moved}, "
          f"buffers moved {buf_moved}, BN in train mode {bn_train}, decoder tensors moved {dec_moved}")
    assert bb_moved == 0 and buf_moved == 0 and bn_train == 0 and dec_moved > 0


@check("(u5) jpeg420 = jpeg + 4:2:0: larger chroma error at the same quality")
def _():
    from PIL import Image
    import apply_capture_shift as acs
    with Image.open(os.path.join(LADDER, CLIP, "com", "0050.png")) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(0)
    j444, j420 = acs.degrade(a, "jpeg", 93, rng), acs.degrade(a, "jpeg420", 93, rng)
    ycc = lambda x: cv2.cvtColor(np.clip(x, 0, 255).astype(np.uint8),   # noqa: E731
                                 cv2.COLOR_RGB2YCrCb).astype(np.float32)
    ref = ycc(a)
    err = {k: np.abs(ycc(v) - ref).mean(axis=(0, 1)) for k, v in (("444", j444), ("420", j420))}
    chroma = {k: float(e[1:].mean()) for k, e in err.items()}
    print(f"       luma |err| 4:4:4 {err['444'][0]:.3f} / 4:2:0 {err['420'][0]:.3f}; "
          f"chroma 4:4:4 {chroma['444']:.3f} / 4:2:0 {chroma['420']:.3f}")
    assert not np.array_equal(j444, j420)
    assert chroma["420"] > 1.2 * chroma["444"]


print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for n, e in FAIL:
        print(f"  FAILED {n}: {e}")
    sys.exit(1)
