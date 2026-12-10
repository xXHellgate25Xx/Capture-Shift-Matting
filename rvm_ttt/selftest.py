"""Self-test for TTTConvGRU. Run this FIRST, before any experiment.

    python selftest.py

Checks, in order of how badly each would waste your time if wrong:

  1. Shape parity with RVM's ConvGRU, 4D and 5D, so the graft cannot silently break the
     decoder.
  2. State persists across frames and actually changes -- a state that never moves means
     the inner loop is not running.
  3. Closed-gate init makes the layer an identity pass-through, so "does not degrade" is
     not trivially satisfied.
  4. The inner reconstruction loss decreases under descent and increases under ascent.
     If ascent does not raise it, the sign convention is wrong.
  5. inner_lr=0 really freezes the fast weights.
  6. Autograd survives no_grad (the inference path) and gradients reach the outer-loop
     parameters under training.
  7. With the PRETRAINED weights (rvm_mobilenetv3.pth in the working directory; missing
     weights FAIL, they do not skip): (a) `decode4_add` at init equals stock exactly, over
     8 frames both as one 5D clip and frame by frame with the state passed back;
     (b) `decode4` (replacement) does NOT equal stock, because it removes the ConvGRU;
     (c) after train_ttt.build_model's freezing, only the TTT layer is trainable.
  8. The divergence guard (`max_drift`): (d) it bounds the drift at a huge inner LR;
     (e) it skips non-finite steps; (f) when it does not fire, the output and state are
     bit-identical to running with the guard off.
  9. (g) `shuffle_targets` changes the fast-weight update at batch 1, the evaluation batch
     size (it used to shuffle across the batch only, a silent no-op there).
 10. Option (C), `decode4_inplace` (ttt_inplace.py), pretrained weights:
     (h) inner_lr 0 equals stock exactly; (i) inner_lr > 0 differs; (j) only the head's P is
     trainable after build_model's freezing; (k) the guard bounds dW at inner_lr 1e6;
     (l) in training the outer gradient reaches P through the inner step; (m) the shuffle
     changes the update at batch 1.

No dataset needed. CPU is fine; it will use CUDA if present. Run from the RVM-TTT root:
    python rvm_ttt/selftest.py
"""

from __future__ import annotations

import copy
import sys
import traceback

import torch
from torch import nn

from ttt_convgru import TTTConvGRU, graft

DEV = "cuda" if torch.cuda.is_available() else "cpu"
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


print(f"device: {DEV}\n")

C, H, W, B, T = 64, 17, 30, 2, 4          # decode4 shapes at HD, downsample_ratio 0.25


@check("4D shape parity with ConvGRU")
def _():
    from importlib import import_module
    try:
        ConvGRU = import_module("model.decoder").ConvGRU
    except Exception:
        print("       (RVM not importable; comparing against expected shapes only)")
        ConvGRU = None

    m = TTTConvGRU(C).to(DEV)
    x = torch.randn(B, C, H, W, device=DEV)
    out, st = m(x, None)
    assert out.shape == x.shape, f"{out.shape} != {x.shape}"
    if ConvGRU is not None:
        g = ConvGRU(C).to(DEV)
        gout, gh = g(x, None)
        assert gout.shape == out.shape, f"ConvGRU {gout.shape} vs TTT {out.shape}"


@check("5D time-series shape parity")
def _():
    m = TTTConvGRU(C).to(DEV)
    x = torch.randn(B, T, C, H, W, device=DEV)
    out, st = m(x, None)
    assert out.shape == x.shape, f"{out.shape} != {x.shape}"


@check("state persists and moves across frames")
def _():
    m = TTTConvGRU(C).to(DEV).eval()
    x = torch.randn(B, C, H, W, device=DEV)
    with torch.no_grad():
        _, s1 = m(x, None)
        _, s2 = m(x, s1)
    w1, w2 = s1[0], s2[0]
    assert w1.shape == (B, m.d, m.d, m.k, m.k), w1.shape
    delta = (w2 - w1).abs().max().item()
    assert delta > 0, "fast weights did not change between frames -- inner loop is inert"
    print(f"       max |dW| across one frame: {delta:.3e}")


@check("closed-gate init is an identity pass-through")
def _():
    m = TTTConvGRU(C, gate_bias_init=-12.0).to(DEV).eval()
    x = torch.randn(B, C, H, W, device=DEV)
    with torch.no_grad():
        out, _ = m(x, None)
    err = (out - x).abs().max().item()
    assert err < 1e-2, f"gate not closed at init: max|out-x| = {err}"
    print(f"       max|out-x| = {err:.3e}")


@check("inner loss falls under descent, rises under ascent")
def _():
    torch.manual_seed(0)
    x = torch.randn(B, C, H, W, device=DEV)

    def trace(ascent):
        torch.manual_seed(0)
        m = TTTConvGRU(C, inner_lr=1.0, inner_ascent=ascent).to(DEV).eval()
        st = None
        losses = []
        with torch.no_grad():
            for _ in range(6):
                k, v = m.theta_k(x), m.theta_v(x)
                if st is None:
                    st = m._init_state(x)
                pred = m._apply_fast(k, st[0], st[1])
                losses.append(m._inner_loss(pred, v).item())
                _, st = m(x, st)
        return losses

    down = trace(False)
    up = trace(True)
    print(f"       descent: {[round(l, 5) for l in down]}")
    print(f"       ascent : {[round(l, 5) for l in up]}")
    assert down[-1] < down[0], f"descent did not reduce inner loss: {down}"
    assert up[-1] > up[0], f"ascent did not raise inner loss: {up}"


@check("inner_lr=0 freezes the fast weights")
def _():
    m = TTTConvGRU(C, inner_lr=0.0).to(DEV).eval()
    x = torch.randn(B, C, H, W, device=DEV)
    with torch.no_grad():
        _, s1 = m(x, None)
        _, s2 = m(x, s1)
    assert torch.equal(s1[0], s2[0]), "fast weights moved with inner_lr=0"


@check("outer-loop parameters receive gradients")
def _():
    m = TTTConvGRU(C).to(DEV).train()
    x = torch.randn(B, T, C, H, W, device=DEV)
    out, _ = m(x, None)
    out.sum().backward()
    for name in ("theta_k", "theta_v", "theta_q", "out_proj", "w0"):
        p = getattr(m, name)
        g = p.grad if isinstance(p, torch.nn.Parameter) else p.weight.grad
        assert g is not None, f"{name} got no gradient"
        assert torch.isfinite(g).all(), f"{name} gradient has non-finite values"


@check("works under torch.no_grad (the inference path)")
def _():
    m = TTTConvGRU(C).to(DEV).eval()
    x = torch.randn(B, C, H, W, device=DEV)
    with torch.no_grad():
        out, st = m(x, None)
    assert torch.isfinite(out).all()


RVM_WEIGHTS = "rvm_mobilenetv3.pth"


def stock_rvm():
    """Pretrained RVM in eval(). FAILS (not skips) if RVM or its weights are missing: the
    exact-equality check below is meaningless on random weights."""
    sys.path.insert(0, ".")
    from model import MattingNetwork
    net = MattingNetwork("mobilenetv3").eval().to(DEV)
    net.load_state_dict(torch.load(RVM_WEIGHTS, map_location=DEV))
    return net


def run_rvm(net, clip):
    """(fgr, pha) for `clip` (B,T,3,H,W): as one 5D call, and frame by frame with the
    recurrent state passed back -- the second is how convert_video(seq_chunk=1) runs."""
    with torch.no_grad():
        fgr5, pha5 = net(clip)[:2]
        rec, fgr4, pha4 = [None] * 4, [], []
        for t in range(clip.shape[1]):
            f, a, *rec = net(clip[:, t], *rec)
            fgr4.append(f)
            pha4.append(a)
    return (fgr5, pha5), (torch.stack(fgr4, 1), torch.stack(pha4, 1))


def rvm_clip():
    torch.backends.cudnn.deterministic = True   # exact comparison: no algorithm drift
    torch.backends.cudnn.benchmark = False
    g = torch.Generator().manual_seed(0)
    return torch.rand(1, 8, 3, 256, 256, generator=g).to(DEV)


@check("(a) decode4_add at init equals stock RVM exactly (pretrained, 8 frames)")
def _():
    clip = rvm_clip()
    ref = run_rvm(stock_rvm(), clip)
    net = stock_rvm()
    graft(net, "decode4_add")
    got = run_rvm(net, clip)
    for mode, r, o in zip(("5D clip", "frame by frame"), ref, got):
        d = max((r[0] - o[0]).abs().max().item(), (r[1] - o[1]).abs().max().item())
        print(f"       {mode}: max|stock - decode4_add| = {d:.3e}")
        assert torch.equal(r[0], o[0]) and torch.equal(r[1], o[1]), f"{mode}: differs, {d:.3e}"


@check("(b) decode4 (replacement) does NOT equal stock RVM (ConvGRU removed)")
def _():
    clip = rvm_clip()
    ref = run_rvm(stock_rvm(), clip)
    net = stock_rvm()
    graft(net, "decode4")
    got = run_rvm(net, clip)
    d = (ref[0][1] - got[0][1]).abs().max().item()
    print(f"       alpha max|stock - decode4| = {d:.3e}")
    assert d > 1e-3, f"replacement matched stock ({d:.3e}): the removal is not happening"


@check("(c) decode4_add after build_model's freezing: only the TTT layer is trainable")
def _():
    net = stock_rvm()
    for p in net.parameters():          # train_ttt.build_model, in the same order
        p.requires_grad_(False)
    ttt = graft(net, "decode4_add")
    ttt.train()
    for p in ttt.parameters():
        p.requires_grad_(True)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    expect = {f"decoder.decode4.gru.ttt.{n}" for n, _ in ttt.named_parameters()}
    assert trainable == expect, f"trainable set differs: {sorted(trainable ^ expect)[:5]}"
    gru = [n for n, _ in net.named_parameters() if n.startswith("decoder.decode4.gru.gru.")]
    assert gru, "the pretrained ConvGRU is not in the network"
    print(f"       {len(expect)} trainable tensors, all under decode4.gru.ttt; "
          f"{len(gru)} ConvGRU tensors kept and frozen")


def drift(m, st):
    """Per-sample ||(w - w0, b - b0)|| / ||w0||, as the guard measures it."""
    w, b = st
    d = ((w - m.w0).double().pow(2).flatten(1).sum(1)
         + (b - m.b0).double().pow(2).flatten(1).sum(1)).sqrt()
    return d / m.w0.double().norm()


@check("(d) guard bounds the drift at inner_lr 1e3 over 30 frames")
def _():
    torch.manual_seed(0)
    m = TTTConvGRU(C, inner_lr=1e3).to(DEV).eval()
    st, worst = None, 0.0
    with torch.no_grad():
        for _ in range(30):
            out, st = m(torch.randn(B, C, H, W, device=DEV), st)
            assert torch.isfinite(out).all() and all(torch.isfinite(t).all() for t in st)
            worst = max(worst, drift(m, st).max().item())
    rep = m.guard_report()
    print(f"       max drift {worst:.6f} (bound {m.max_drift}); guard {rep}")
    assert worst <= m.max_drift * (1 + 1e-5), f"drift {worst} exceeds {m.max_drift}"
    assert rep["clipped"] > 0, "the guard never fired at inner_lr 1e3"


@check("(e) guard skips non-finite steps (inner_lr = inf leaves the state at w0, b0)")
def _():
    m = TTTConvGRU(C, inner_lr=float("inf")).to(DEV).eval()
    st = None
    with torch.no_grad():
        for _ in range(4):
            out, st = m(torch.randn(B, C, H, W, device=DEV), st)
    assert torch.equal(st[0], m.w0.unsqueeze(0).expand_as(st[0]))
    assert torch.equal(st[1], m.b0.unsqueeze(0).expand_as(st[1]))
    rep = m.guard_report()
    print(f"       guard {rep}")
    assert rep["skipped"] == 4 * B and rep["clipped"] == 0, rep


@check("(f) guard inactive at inner_lr 1.0: bit-identical to max_drift=None")
def _():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    on = TTTConvGRU(C).to(DEV).eval()
    off = copy.deepcopy(on)
    off.max_drift = None
    x = torch.randn(B, T, C, H, W, device=DEV)
    with torch.no_grad():
        o1, s1 = on(x, None)
        o2, s2 = off(x, None)
    assert torch.equal(o1, o2) and torch.equal(s1[0], s2[0]) and torch.equal(s1[1], s2[1])
    rep = on.guard_report()
    print(f"       max drift {drift(on, s1).max().item():.3e}; guard {rep}")
    assert rep == {"clipped": 0, "skipped": 0}, rep


@check("(g) shuffle_targets changes the update at batch 1 (spatial shuffle)")
def _():
    torch.manual_seed(0)
    plain = TTTConvGRU(C).to(DEV).eval()
    shuf = copy.deepcopy(plain)
    shuf.shuffle_targets = True
    x = torch.randn(1, C, H, W, device=DEV)
    with torch.no_grad():
        _, s1 = plain(x, None)
        _, s2 = shuf(x, None)
    assert all(torch.isfinite(t).all() for t in s2)
    d = (s1[0] - s2[0]).abs().max().item()
    print(f"       max|w_plain - w_shuffled| after one frame = {d:.3e}")
    assert d > 0, "shuffle_targets left the update unchanged at batch 1"


def inplace_rvm(**kw):
    net = stock_rvm()
    head = graft(net, "decode4_inplace", **kw)
    return net, head


def rec_states(net, clip):
    """Frame-by-frame run; returns the decode4 state after each frame."""
    rec, out = [None] * 4, []
    with torch.no_grad():
        for t in range(clip.shape[1]):
            f, a, *rec = net(clip[:, t], *rec)
            out.append(rec[3])
    return out


@check("(h) decode4_inplace at inner_lr 0 equals stock RVM exactly (pretrained, 8 frames)")
def _():
    clip = rvm_clip()
    ref = run_rvm(stock_rvm(), clip)
    got = run_rvm(inplace_rvm(inner_lr=0.0)[0], clip)
    for mode, r, o in zip(("5D clip", "frame by frame"), ref, got):
        d = max((r[0] - o[0]).abs().max().item(), (r[1] - o[1]).abs().max().item())
        print(f"       {mode}: max|stock - inplace lr0| = {d:.3e}")
        assert torch.equal(r[0], o[0]) and torch.equal(r[1], o[1]), f"{mode}: differs, {d:.3e}"


@check("(i) decode4_inplace at inner_lr 1.0 differs from stock (the updates act)")
def _():
    clip = rvm_clip()
    torch.manual_seed(0)
    ref = run_rvm(stock_rvm(), clip)[1]
    got = run_rvm(inplace_rvm(inner_lr=1.0)[0], clip)[1]
    d = (ref[1] - got[1]).abs().max().item()
    print(f"       alpha max|stock - inplace lr1| = {d:.3e} (P untrained)")
    assert d > 0, "inner updates changed nothing"


@check("(j) decode4_inplace after build_model's freezing: only the head's P is trainable")
def _():
    net = stock_rvm()
    for p in net.parameters():
        p.requires_grad_(False)
    head = graft(net, "decode4_inplace")
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    trainable = {n for n, p in net.named_parameters() if p.requires_grad}
    expect = {"decoder.decode4.gru.head.P.weight", "decoder.decode4.gru.head.P.bias"}
    assert trainable == expect, f"trainable: {sorted(trainable)}"
    gru = [n for n, _ in net.named_parameters() if n.startswith("decoder.decode4.gru.gru.")]
    assert len(gru) == 4, gru
    print(f"       trainable {sorted(trainable)}; {len(gru)} ConvGRU tensors frozen")


@check("(k) decode4_inplace guard bounds dW at inner_lr 1e6 (finite, drift <= 1)")
def _():
    net, head = inplace_rvm(inner_lr=1e6)
    states = rec_states(net, rvm_clip())
    worst = max(head.state_stats(None, s)[1] for s in states)
    assert all(torch.isfinite(p).all() for s in states for p in s[1]), "non-finite dW"
    rep = head.guard_report()
    print(f"       max drift {worst:.6f}; guard {rep}")
    assert worst <= 1.0 + 1e-5 and rep["clipped"] > 0, (worst, rep)


@check("(l) decode4_inplace training: outer gradient reaches P through the inner step")
def _():
    net = stock_rvm()
    for p in net.parameters():
        p.requires_grad_(False)
    head = graft(net, "decode4_inplace", inner_lr=1.0)
    head.train()
    for p in head.parameters():
        p.requires_grad_(True)
    clip = rvm_clip()[:, :4, :, :128, :128]
    pha = net(clip)[1]
    pha.mean().backward()
    g = head.P.weight.grad
    assert g is not None and torch.isfinite(g).all(), "no or non-finite gradient on P"
    print(f"       |grad P| = {g.abs().sum().item():.3e}")
    assert g.abs().sum().item() > 0, "gradient on P is exactly zero"


@check("(m) decode4_inplace shuffle_targets changes the update at batch 1")
def _():
    clip = rvm_clip()[:, :3]
    torch.manual_seed(0)
    net, head = inplace_rvm(inner_lr=1.0)
    plain = rec_states(net, clip)[-1][1]
    head.shuffle_targets = True
    shuf = rec_states(net, clip)[-1][1]
    d = max((a - b).abs().max().item() for a, b in zip(plain, shuf))
    print(f"       max|dW_plain - dW_shuffled| after 3 frames = {d:.3e}")
    assert d > 0, "shuffle_targets left the update unchanged"


@check("(n) decode4_inplace stats_targets: a distinct, finite update; lr 0 still exact")
def _():
    clip = rvm_clip()[:, :3]
    torch.manual_seed(0)
    net, head = inplace_rvm(inner_lr=1.0)
    plain = rec_states(net, clip)[-1][1]
    head.stats_targets = True
    stats = rec_states(net, clip)[-1][1]
    assert all(torch.isfinite(p).all() for p in stats), "non-finite dW under stats_targets"
    d = max((a - b).abs().max().item() for a, b in zip(plain, stats))
    print(f"       max|dW_plain - dW_stats| after 3 frames = {d:.3e}")
    assert d > 0, "stats_targets left the update unchanged"
    ref = run_rvm(stock_rvm(), rvm_clip())[1]
    got = run_rvm(inplace_rvm(inner_lr=0.0, stats_targets=True)[0], rvm_clip())[1]
    assert torch.equal(ref[1], got[1]), "stats_targets at lr 0 is not stock"


@check("(o) decode4_inplace zero_targets: a distinct, finite update")
def _():
    clip = rvm_clip()[:, :3]
    torch.manual_seed(0)
    net, head = inplace_rvm(inner_lr=1.0)
    plain = rec_states(net, clip)[-1][1]
    head.zero_targets = True
    zero = rec_states(net, clip)[-1][1]
    assert all(torch.isfinite(p).all() for p in zero), "non-finite dW under zero_targets"
    d = max((a - b).abs().max().item() for a, b in zip(plain, zero))
    print(f"       max|dW_plain - dW_zero| after 3 frames = {d:.3e}")
    assert d > 0, "zero_targets left the update unchanged"


@check("(p) decode4_inplace loss_kind corr: lr 0 exact, update finite and != mse, stats -> stock")
def _():
    clip = rvm_clip()
    ref = run_rvm(stock_rvm(), clip)[1]
    got = run_rvm(inplace_rvm(inner_lr=0.0, loss_kind="corr")[0], clip)[1]
    assert torch.equal(ref[1], got[1]), "corr at lr 0 is not stock"
    torch.manual_seed(0)
    net, head = inplace_rvm(inner_lr=1.0)
    mse = rec_states(net, clip[:, :3])[-1][1]
    head.loss_kind = "corr"
    corr = rec_states(net, clip[:, :3])[-1][1]
    assert all(torch.isfinite(p).all() for p in corr), "non-finite dW under corr"
    d = max((a - b).abs().max().item() for a, b in zip(mse, corr))
    n = max(p.abs().max().item() for p in corr)
    print(f"       corr: max|dW| {n:.3e}, max|dW_mse - dW_corr| {d:.3e}")
    assert d > 0 and n > 0, "corr gave no update, or the mse update"
    head.stats_targets = True
    st = rec_states(net, clip[:, :3])[-1][1]
    assert all(torch.equal(p, torch.zeros_like(p)) for p in st), "corr + stats moved dW"
    got = run_rvm(inplace_rvm(inner_lr=1.0, loss_kind="corr", stats_targets=True)[0], clip)[1]
    assert torch.equal(ref[1], got[1]), "corr + stats targets at lr 1 is not stock"


print()
print(f"{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    for n, e in FAIL:
        print(f"  FAILED {n}: {e}")
    sys.exit(1)
print("\nAll green. Note the ascent check: if it ever starts FAILING on real data -- that "
      "is, if ascent does not raise the inner loss -- the sign convention has drifted and "
      "arm 6 is measuring nothing.")
