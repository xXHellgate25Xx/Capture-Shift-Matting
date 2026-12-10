"""Self-test for option (D), `decode4_pixel` (ttt_perpixel.py), and the random-direction
control of option (C2) (ttt_inplace.py). Run it after selftest.py, from the RVM-TTT root:

    python rvm_ttt/selftest_pixel.py

Needs the PRETRAINED weights (rvm_mobilenetv3.pth in the working directory); missing
weights FAIL. Checks (tasks.md 2026-10-20, PLAN D):
  (q1) decode4_pixel at inner_lr 0 equals stock exactly, even with random (trained-like)
       views and a non-zero out_proj: W_0 = 0 makes the capacity arm stock by construction.
  (q2) at inner_lr 0.5 with a non-zero out_proj, the output differs (the memory acts).
  (q3) after build_model's freezing, only the views and out_proj are trainable.
  (q4) NLMS: one step at eta = 1 on one pixel gives W k = v exactly (closed form).
  (q5) the guard caps ||W_p||_F at max_norm under a huge eta, and skips non-finite steps.
  (q6) shuffled, stats and random-direction targets each change the update; zero targets
       leave W at exactly 0 and the output exactly stock.
  (q7) in training, the outer gradient reaches theta_K, theta_V, theta_Q and out_proj.
  (r1) option C2's random_direction: a finite update of the same per-sample norm as the
       corr gradient, in a different direction.
Paper 1 baseline and metrics (tasks.md 2026-10-26, items 2-3):
  (s1) OnlineBN at momentum 0 equals stock exactly.
  (s2) at momentum 0.1 the output differs, only BN buffers move (never a parameter), and
       reset() restores the trained statistics exactly.
  (s3) reset per clip: the same clip run twice, with a reset between, gives identical alpha.
  (s4) momentum 1 equals BatchNorm in train mode at batch 1 (pure per-frame statistics):
       one layer in fp32, and the whole of RVM in fp64 (2026-10-27).
  (s5) score(extra=Grad, Conn): both 0 when pred = truth and > 0 otherwise; MAD, MSE and
       dtSSD unchanged by `extra`.
Plan E/F (tasks.md 2026-10-27):
  (s6) RVM ResNet-50 (rvm_resnet50.pth; missing = FAIL): decode4_inplace has 128 GRU
       channels, equals stock exactly at inner_lr 0 and differs at inner_lr 0.3.
  (s7) train_aug's torch blur equals apply_capture_shift._motion_blur (lengths 1.28, 3.37).
  (s8) train_aug trains exactly the intended parameters (221,376 for --train gru); after
       one optimiser step nothing else moved and no BatchNorm statistic changed.
Plan H (tasks.md 2026-11-07):
  (s9) train_aug --ttt corr: decoder + P train jointly (566,768 parameters); the outer
       gradient reaches P AND the base ConvGRU weights through the inner step; after one
       optimiser step the exported rvm_jt + ttt_jt, loaded the way run_arms loads them,
       reproduce the trained model's alpha exactly (eval, same inner LR).
Plan J (tasks.md 2026-11-22):
  (t1) run_stock_models' MODNet adapter (repo ../MODNet, webcam checkpoint; missing = FAIL):
       a 512x288 frame enters the network as 896x512 in [-1, 1], the matte comes back as
       512x288 in [0, 1], and two runs are bit-identical.
Plan K (tasks.md 2026-11-22), modnet_part2 on a synthetic 6-frame clip:
  (t2) soc_online at LR 0 (the capacity arm) writes exactly stock's alpha and leaves the weights
       untouched.
  (t3) soc_online at LR 1e-4 moves the weights, and reset() restores them exactly.
  (t4) StepCtl: "random" keeps each gradient's norm and changes its direction; "ascent"
       negates it.
"""

from __future__ import annotations

import sys
import traceback

import torch
from torch import nn

from ttt_convgru import graft

DEV = "cuda" if torch.cuda.is_available() else "cpu"
RVM_WEIGHTS = "rvm_mobilenetv3.pth"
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


def stock_rvm():
    sys.path.insert(0, ".")
    from model import MattingNetwork
    net = MattingNetwork("mobilenetv3").eval().to(DEV)
    net.load_state_dict(torch.load(RVM_WEIGHTS, map_location=DEV))
    return net


def clip(t=8):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    g = torch.Generator().manual_seed(0)
    return torch.rand(1, t, 3, 256, 256, generator=g).to(DEV)


def alphas(net, c):
    rec, out = [None] * 4, []
    with torch.no_grad():
        for t in range(c.shape[1]):
            f, a, *rec = net(c[:, t], *rec)
            out.append(a)
    return torch.stack(out, 1), rec


def pixel_rvm(seed=1, **kw):
    net = stock_rvm()
    head = graft(net, "decode4_pixel", **kw)
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in head.parameters():
            p.copy_(torch.randn_like(p) * 0.1)        # non-zero out_proj: the strong case
    return net, head


print(f"device: {DEV}\n")


@check("(q1) decode4_pixel at inner_lr 0 equals stock exactly (non-zero views and out_proj)")
def _():
    c = clip()
    ref = alphas(stock_rvm(), c)[0]
    got = alphas(pixel_rvm(inner_lr=0.0)[0], c)[0]
    print(f"       max|stock - pixel lr0| = {(ref - got).abs().max().item():.3e}")
    assert torch.equal(ref, got), "lr 0 is not stock"


@check("(q2) decode4_pixel at inner_lr 0.5 differs from stock (the memory acts)")
def _():
    c = clip()
    ref = alphas(stock_rvm(), c)[0]
    got, rec = alphas(pixel_rvm(inner_lr=0.5)[0], c)
    d = (ref - got).abs().max().item()
    print(f"       max|stock - pixel lr0.5| = {d:.3e}; max|W| {rec[3][1].abs().max().item():.3e}")
    assert d > 0, "the memory changed nothing"


@check("(q3) after build_model's freezing, only the views and out_proj are trainable")
def _():
    net = stock_rvm()
    for p in net.parameters():
        p.requires_grad_(False)
    head = graft(net, "decode4_pixel")
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    got = {n for n, p in net.named_parameters() if p.requires_grad}
    want = {f"decoder.decode4.gru.head.{m}.weight"
            for m in ("theta_K", "theta_Q", "theta_V", "out_proj")}
    assert got == want, f"trainable: {sorted(got)}"
    print(f"       trainable {sum(p.numel() for p in head.parameters()):,} parameters")


@check("(q4) NLMS: one step at eta 1 on one pixel gives W k = v exactly")
def _():
    from ttt_perpixel import PixelHead, PerPixelTTTGRU
    head = PixelHead(4, d=3, inner_lr=1.0, max_norm=None, eps=0.0).to(DEV).double()
    gru = nn.Module()
    gru.channels = 4
    wrap = PerPixelTTTGRU(gru, head)
    h, x = torch.randn(1, 4, 1, 1, device=DEV).double(), torch.randn(1, 4, 1, 1, device=DEV).double()
    w = wrap._step_w(torch.zeros(1, 1, 4, 3, device=DEV).double(), h, x)
    k = head.theta_K(h).flatten(2).transpose(1, 2)[0, 0]
    v = head.theta_V(x).flatten(2).transpose(1, 2)[0, 0]
    err = (w[0, 0] @ k - v).abs().max().item()
    print(f"       max|W k - v| after one step = {err:.3e}")
    assert err < 1e-12, err


@check("(q5) guard: ||W_p|| capped at max_norm under eta 1e6; non-finite steps skipped")
def _():
    net, head = pixel_rvm(inner_lr=1e6, max_norm=10.0)
    _, rec = alphas(net, clip(4))
    worst = rec[3][1].flatten(2).norm(dim=2).max().item()
    rep = head.guard_report()
    print(f"       max ||W_p|| {worst:.4f}; guard {rep}")
    assert worst <= 10.0 * (1 + 1e-5) and rep["clipped"] > 0, (worst, rep)
    net, head = pixel_rvm(inner_lr=float("inf"))
    _, rec = alphas(net, clip(3))
    assert torch.isfinite(rec[3][1]).all() and head.guard_report()["skipped"] > 0


@check("(q6) shuffled / stats / random change the update; zero targets stay exactly stock")
def _():
    c = clip(3)
    base = alphas(pixel_rvm(inner_lr=0.5)[0], c)[1][3][1]
    for flag in ("shuffle_targets", "stats_targets", "random_direction"):
        torch.manual_seed(0)
        w = alphas(pixel_rvm(inner_lr=0.5, **{flag: True})[0], c)[1][3][1]
        d = (w - base).abs().max().item()
        print(f"       {flag}: max|W - W_plain| = {d:.3e}")
        assert torch.isfinite(w).all() and d > 0, flag
    net, _ = pixel_rvm(inner_lr=0.5, zero_targets=True)
    got, rec = alphas(net, clip())
    assert torch.equal(rec[3][1], torch.zeros_like(rec[3][1])), "zero targets moved W"
    assert torch.equal(alphas(stock_rvm(), clip())[0], got), "zero targets are not stock"


@check("(q7) training: the outer gradient reaches theta_K, theta_V, theta_Q and out_proj")
def _():
    net = stock_rvm()
    for p in net.parameters():
        p.requires_grad_(False)
    head = graft(net, "decode4_pixel", inner_lr=0.5)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in head.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    net(clip(4)[:, :, :, :128, :128])[1].mean().backward()
    for n, p in head.named_parameters():
        g = p.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, n
        print(f"       |grad {n}| = {g.abs().sum().item():.3e}")


@check("(r1) C2 random_direction: same per-sample norm as the corr step, other direction")
def _():
    from ttt_inplace import _sq_norm
    c = clip(3)
    norms = {}
    for rnd in (False, True):
        net = stock_rvm()
        head = graft(net, "decode4_inplace", inner_lr=1.0, loss_kind="corr",
                     random_direction=rnd, max_drift=None)
        torch.manual_seed(0)
        with torch.no_grad():
            head.P.weight.normal_(0, 0.05)
        rec, steps = [None] * 4, []
        with torch.no_grad():
            for t in range(c.shape[1]):
                prev = None if rec[3] is None else rec[3][1]
                _, _, *rec = net(c[:, t], *rec)
                if prev is not None:
                    steps.append(tuple(a - b for a, b in zip(rec[3][1], prev)))
        # the FIRST update starts from dW = 0 in both runs, so the corr gradient is the same
        norms[rnd] = (float(_sq_norm(steps[0]).sqrt()), steps[0])
    d = max((a - b).abs().max().item() for a, b in zip(norms[False][1], norms[True][1]))
    print(f"       first-step norm corr {norms[False][0]:.6e}, random {norms[True][0]:.6e}; "
          f"max|diff| {d:.3e}")
    assert d > 0 and all(torch.isfinite(p).all() for p in norms[True][1])
    rel = abs(norms[True][0] / norms[False][0] - 1)
    assert norms[False][0] > 0 and rel < 1e-4, f"norms differ by {rel:.2e}"


def bn_rvm(m):
    from bn_adapt import OnlineBN
    net = stock_rvm()
    return net, OnlineBN(net, m)


@check("(s1) OnlineBN at momentum 0 equals stock exactly")
def _():
    c = clip()
    ref = alphas(stock_rvm(), c)[0]
    net, bn = bn_rvm(0.0)
    got = alphas(net, c)[0]
    print(f"       {bn}; {bn.updates} BN updates; max|diff| {(ref - got).abs().max().item():.3e}")
    assert bn.updates > 0 and torch.equal(ref, got), "momentum 0 is not stock"


@check("(s2) momentum 0.1: output differs, only BN buffers move, reset restores them")
def _():
    c = clip()
    ref = alphas(stock_rvm(), c)[0]
    net, bn = bn_rvm(0.1)
    params = {n: p.detach().clone() for n, p in net.named_parameters()}
    got = alphas(net, c)[0]
    d = (ref - got).abs().max().item()
    moved = max((b.running_mean - mu).abs().max().item() for b, (mu, _) in zip(bn.bns, bn.saved))
    print(f"       max|stock - bn0.1| {d:.3e}; max running-mean move {moved:.3e}")
    assert d > 0 and moved > 0
    assert all(torch.equal(p, params[n]) for n, p in net.named_parameters()), "a parameter moved"
    bn.reset()
    assert all(torch.equal(b.running_mean, mu) and torch.equal(b.running_var, v)
               for b, (mu, v) in zip(bn.bns, bn.saved)), "reset did not restore"


@check("(s3) reset per clip: the same clip twice, reset between, gives identical alpha")
def _():
    c = clip()
    net, bn = bn_rvm(0.3)
    first = alphas(net, c)[0]
    unreset = alphas(net, c)[0]
    bn.reset()
    second = alphas(net, c)[0]
    print(f"       without reset max|diff| {(first - unreset).abs().max().item():.3e}")
    assert torch.equal(first, second), "reset does not make clips independent"


@check("(s4) momentum 1 equals BatchNorm in train mode at batch 1 (one layer fp32; RVM fp64)")
def _():
    from bn_adapt import OnlineBN
    torch.manual_seed(0)
    layer = nn.BatchNorm2d(16).to(DEV).eval()
    layer.running_mean.normal_(0, 1)
    layer.running_var.uniform_(0.5, 2)
    x = torch.randn(1, 16, 18, 32, device=DEV) * 3 + 1
    ref = nn.BatchNorm2d(16).to(DEV).train()
    OnlineBN(layer, 1.0)
    with torch.no_grad():
        want, got = ref(x), layer(x)
    d1 = (want - got).abs().max().item()
    # Whole network: fp32 rounding (different reductions) is chaotic on a noise clip, where
    # alpha flips between 0 and 1, so the end-to-end identity is checked in fp64.
    c = clip().double()
    ref_net = stock_rvm().double()
    for mod in ref_net.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.train()
    net = stock_rvm().double()
    OnlineBN(net, 1.0)
    d2 = (alphas(ref_net, c)[0] - alphas(net, c)[0]).abs().max().item()
    print(f"       one layer fp32 max|diff| {d1:.3e}; RVM fp64 max|alpha diff| {d2:.3e}")
    assert d1 < 1e-5 and d2 < 1e-6, (d1, d2)


@check("(s5) score(extra=Grad, Conn): 0 on truth, > 0 off it; MAD/MSE/dtSSD unchanged")
def _():
    import os
    import tempfile
    import cv2
    import numpy as np
    sys.path.insert(0, "tier_a")
    from run_arms import full_metric_fns
    from validate_spectrum import score
    from evaluation.evaluate_hr import MetricMAD, MetricMSE, MetricDTSSD
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        dirs = {k: os.path.join(tmp, k) for k in ("true", "same", "off")}
        for d in dirs.values():
            os.makedirs(d)
        for i in range(4):
            t = np.zeros((72, 128), np.uint8)
            cv2.circle(t, (40 + 8 * i, 36), 20, 255, -1)
            t = cv2.GaussianBlur(t, (9, 9), 3)
            o = np.clip(t.astype(int) + rng.integers(-40, 41, t.shape), 0, 255).astype(np.uint8)
            for k, img in (("true", t), ("same", t), ("off", o)):
                cv2.imwrite(os.path.join(dirs[k], f"{i:04d}.png"), img)
        m = (MetricMAD(), MetricMSE(), MetricDTSSD())
        same = score(dirs["true"], dirs["same"], *m, warmup=1, extra=full_metric_fns())
        off = score(dirs["true"], dirs["off"], *m, warmup=1, extra=full_metric_fns())
        base = score(dirs["true"], dirs["off"], *m, warmup=1)
    print(f"       same {same}\n       off  {off}")
    assert same["grad"] == 0 and same["conn"] == 0, same
    assert off["grad"] > 0 and off["conn"] > 0, off
    assert all(off[k] == base[k] for k in ("mad", "mse", "dtssd")), (off, base)


@check("(s6) ResNet-50: decode4_inplace has 128 channels, lr 0 = stock exactly, lr 0.3 adapts")
def _():
    # Checked on the decode4 state as well as alpha: on a pure-noise clip ResNet-50 RVM
    # can saturate alpha at 0 or 1 everywhere, and then alpha alone cannot show an update
    # (2026-10-27: the first version passed lr 0 and failed lr 0.3 for that reason).
    sys.path.insert(0, ".")
    from model import MattingNetwork
    def r50():
        net = MattingNetwork("resnet50").eval().to(DEV)
        net.load_state_dict(torch.load("rvm_resnet50.pth", map_location=DEV))
        return net
    c = clip()
    ref, ref_rec = alphas(r50(), c)
    net = r50()
    head = graft(net, "decode4_inplace", inner_lr=0.0)
    got, got_rec = alphas(net, c)
    net2 = r50()
    graft(net2, "decode4_inplace", inner_lr=0.3, loss_kind="corr")
    a2, rec2 = alphas(net2, c)
    soft = ((ref > 0) & (ref < 1)).float().mean().item()
    dw = max(p.abs().max().item() for p in rec2[3][1])
    dh = (ref_rec[3] - rec2[3][0]).abs().max().item()
    print(f"       channels {head.channels}; alpha soft fraction {soft:.3f}; "
          f"lr0: max|alpha diff| {(ref - got).abs().max().item():.1e}, "
          f"max|h diff| {(ref_rec[3] - got_rec[3][0]).abs().max().item():.1e}; "
          f"lr0.3: max|dW| {dw:.3e}, max|h diff| {dh:.3e}")
    assert head.channels == 128
    assert torch.equal(ref, got) and torch.equal(ref_rec[3], got_rec[3][0]), "lr 0 is not stock"
    assert dw > 0 and dh > 0, "lr 0.3 did not adapt"


@check("(s7) train_aug's torch blur equals apply_capture_shift._motion_blur")
def _():
    import numpy as np
    sys.path.insert(0, "tier_a")
    from apply_capture_shift import _motion_blur
    from train_aug import motion_blur
    a = np.random.default_rng(0).uniform(0, 255, (72, 128, 3))
    for length in (1.28, 3.37):
        want = _motion_blur(a, length) / 255.0
        x = torch.from_numpy(a / 255.0).permute(2, 0, 1)[None, None].float().to(DEV)
        got = motion_blur(x, length)[0, 0].permute(1, 2, 0).cpu().double().numpy()
        d = float(np.abs(want - got).max())
        print(f"       length {length}: max|numpy - torch| {d:.2e}")
        assert d < 1e-5, (length, d)


@check("(s8) train_aug: only the intended parameters move; BatchNorm statistics fixed")
def _():
    sys.path.insert(0, "tier_a")
    from torch.optim import Adam
    from train_aug import select_trainable, alpha_objective
    for mode in ("gru", "decoder"):
        net = stock_rvm()
        params = select_trainable(net, mode)
        n = sum(p.numel() for p in params)
        before = {k: v.detach().clone() for k, v in net.state_dict().items()}
        torch.manual_seed(0)
        src = torch.rand(1, 3, 3, 128, 128, device=DEV)
        pha = torch.rand(1, 3, 1, 128, 128, device=DEV)
        opt = Adam(params, lr=1e-3)
        alpha_objective(net, src, pha, src, 1.0).backward()
        opt.step()
        mine = {id(p) for p in params}
        names = {n_ for n_, p in net.named_parameters() if id(p) in mine}
        after = net.state_dict()
        moved = {k for k in before if not torch.equal(before[k], after[k])}
        bn_stats = {k for k in moved if "running_" in k or "num_batches" in k}
        print(f"       {mode}: {n:,} trainable; {len(moved)} tensors moved; "
              f"BN stats moved {len(bn_stats)}")
        assert moved and moved <= names and not bn_stats, (mode, sorted(moved - names)[:3])
        if mode == "gru":
            assert n == 221376, n


@check("(s9) train_aug --ttt: joint gradients reach P and the GRU; exported files reproduce it")
def _():
    sys.path.insert(0, "tier_a")
    from types import SimpleNamespace
    from torch.optim import Adam
    from train_aug import select_trainable, alpha_objective, export_jt
    net = stock_rvm()
    head = graft(net, "decode4_inplace", inner_lr=0.3, loss_kind="corr")
    params = select_trainable(net, "decoder")
    head.train()
    n = sum(p.numel() for p in params)
    torch.manual_seed(0)
    src = torch.rand(1, 3, 3, 128, 128, device=DEV)
    pha = torch.rand(1, 3, 1, 128, 128, device=DEV)
    alpha_objective(net, src, pha, src, 1.0).backward()
    gp = head.P.weight.grad
    gw = net.decoder.decode4.gru.gru.ih[0].weight.grad
    print(f"       {n:,} trainable; |grad P| {gp.abs().sum().item():.3e}; "
          f"|grad GRU ih| {gw.abs().sum().item():.3e}")
    assert n == 566768 and gp.abs().sum() > 0 and gw.abs().sum() > 0
    Adam(params, lr=1e-3).step()
    head.eval()
    rvm, ttt = export_jt(net, head, SimpleNamespace(inner_lr=0.3, ttt="corr"), 1)
    fresh = stock_rvm()
    fresh.load_state_dict(rvm)                            # strict: stock key names
    head2 = graft(fresh, "decode4_inplace", inner_lr=ttt["inner_lr"], loss_kind="corr")
    head2.load_state_dict(ttt["ttt_state_dict"])
    head2.eval()
    c = clip(4)
    a1, a2 = alphas(net, c)[0], alphas(fresh, c)[0]
    print(f"       exported vs trained max|alpha diff| {(a1 - a2).abs().max().item():.3e}; "
          f"vs stock {(a1 - alphas(stock_rvm(), c)[0]).abs().max().item():.3e}")
    assert torch.equal(a1, a2), "exported files do not reproduce the trained model"


@check("(t1) MODNet adapter: 896x512 input in [-1, 1], 512x288 matte in [0, 1], deterministic")
def _():
    import os
    import numpy as np
    sys.path.insert(0, "tier_a")
    from run_stock_models import MODNetAdapter
    repo = os.path.abspath(os.path.join("..", "MODNet"))
    ckpt = os.path.join(repo, "pretrained", "modnet_webcam_portrait_matting.ckpt")
    ad = MODNetAdapter(repo, ckpt)
    rgb = np.random.default_rng(0).integers(0, 256, (288, 512, 3), dtype=np.uint8)
    x = ad.preprocess(rgb)
    m1, m2 = ad.matte(rgb), ad.matte(rgb)
    print(f"       input {tuple(x.shape)} range [{x.min().item():.3f}, {x.max().item():.3f}]; "
          f"matte {m1.shape} range [{m1.min():.3f}, {m1.max():.3f}]")
    assert tuple(x.shape) == (1, 3, 512, 896) and x.min() >= -1 and x.max() <= 1
    assert m1.shape == (288, 512) and m1.min() >= -1e-6 and m1.max() <= 1 + 1e-6
    assert np.array_equal(m1, m2), "MODNet adapter is not deterministic"


def modnet_runner():
    import os
    from types import SimpleNamespace
    sys.path.insert(0, "tier_a")
    from modnet_part2 import Runner
    repo = os.path.abspath(os.path.join("..", "MODNet"))
    base = os.path.join(repo, "pretrained", "modnet_webcam_portrait_matting.ckpt")
    return Runner(SimpleNamespace(modnet_repo=repo, base=base, seed=0))


def synthetic_clip(tmp, n=6):
    import os
    import cv2
    import numpy as np
    com = os.path.join(tmp, "com")
    os.makedirs(com)
    rng = np.random.default_rng(0)
    for i in range(n):
        img = np.full((288, 512, 3), 40, np.uint8)
        cv2.ellipse(img, (256 + 4 * i, 150), (60, 110), 0, 0, 360, (200, 170, 150), -1)
        img = np.clip(img.astype(int) + rng.integers(-10, 11, img.shape), 0, 255)
        cv2.imwrite(os.path.join(com, f"{i:04d}.png"), img.astype(np.uint8))
    return com


@check("(t2) MODNet soc_online at LR 0 = stock exactly; weights untouched")
def _():
    import os
    import tempfile
    import numpy as np
    import cv2
    R = modnet_runner()
    with tempfile.TemporaryDirectory() as tmp:
        com = synthetic_clip(tmp)
        R.reset()
        R.run_clip(com, os.path.join(tmp, "a"), "none", 0.0)
        R.run_clip(com, os.path.join(tmp, "b"), "capacity", 0.0)
        same = all(np.array_equal(cv2.imread(os.path.join(tmp, "a", f), 0),
                                  cv2.imread(os.path.join(tmp, "b", f), 0))
                   for f in sorted(os.listdir(os.path.join(tmp, "a"))))
    sd = R.ad.net.state_dict()
    untouched = all(torch.equal(sd[k], R.base_sd[k]) for k in sd)
    print(f"       alpha identical {same}; weights untouched {untouched}")
    assert same and untouched


@check("(t3) MODNet soc_online at LR 1e-4 moves the weights; reset() restores them")
def _():
    import os
    import tempfile
    R = modnet_runner()
    with tempfile.TemporaryDirectory() as tmp:
        com = synthetic_clip(tmp)
        R.run_clip(com, os.path.join(tmp, "c"), "soc_online", 1e-4)
    sd = R.ad.net.state_dict()
    moved = max((sd[k].float() - R.base_sd[k].float()).abs().max().item()
                for k in sd if sd[k].is_floating_point())
    R.reset()
    sd = R.ad.net.state_dict()
    restored = all(torch.equal(sd[k], R.base_sd[k]) for k in sd)
    print(f"       max weight move {moved:.3e}; restored {restored}")
    assert moved > 0 and restored


@check("(t4) StepCtl: random keeps the gradient norm, changes direction; ascent negates")
def _():
    sys.path.insert(0, "tier_a")
    from modnet_part2 import StepCtl
    for mode in ("random", "ascent"):
        torch.manual_seed(1234)        # not 0: StepCtl's own generator is seeded 0, and
        lin = nn.Linear(16, 8).to(DEV)  # manual_seed also seeds the default CUDA generator
        g = {n: torch.randn_like(p) for n, p in lin.named_parameters()}
        for n, p in lin.named_parameters():
            p.grad = g[n].clone()
        ctl = StepCtl(lin.parameters(), 0.0, mode)
        ctl.step()                                   # lr 0: only the gradient edit is visible
        for n, p in lin.named_parameters():
            if mode == "random":
                rel = abs(p.grad.norm().item() / g[n].norm().item() - 1)
                cos = torch.nn.functional.cosine_similarity(p.grad.flatten(), g[n].flatten(), 0)
                assert rel < 1e-5 and abs(cos.item()) < 0.9, (n, rel, cos.item())
            else:
                assert torch.equal(p.grad, -g[n]), n
    print("       random: norm kept, direction changed; ascent: exact negation")


print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for n, e in FAIL:
        print(f"  FAILED {n}: {e}")
    sys.exit(1)
