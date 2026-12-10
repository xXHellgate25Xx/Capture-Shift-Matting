"""TTTConvGRU - a test-time-trained layer that drops into RVM's ConvGRU slot.

WHAT THIS IS
    RVM's recurrent decoder carries temporal state in four ConvGRUs (model/decoder.py).
    Each block splits its features `a, b = x.split(C//2)`, runs only `b` through
    ConvGRU(C//2), and re-concatenates. This module has the identical signature

        forward(x, h) -> (out, h)

    so it can replace any of them without touching the surrounding blocks. Where ConvGRU
    carries an ACTIVATION state, this carries FAST WEIGHTS: the hidden state is itself a
    small convolutional model, updated by one self-supervised gradient step per frame.

    Replacing a ConvGRU DELETES its pretrained per-pixel memory, so a replaced network is
    stock MINUS that ConvGRU at init, not stock (tasks.md ADDENDUM 37). The `*_add` graft
    points keep the ConvGRU and add this layer on its output (`TTTResidualGRU`), which is
    bit-identical to stock at init because `out_proj` is zeroed.

WHY CONVOLUTIONAL INNER MODEL
    ViT3 (arXiv 2512.01643, CVPR 2026 Oral) reports that convolutional inner models suit
    visual TTT, that MSE/Huber beats MAE/L1 (losses whose mixed second derivative
    vanishes are unsuitable), and that a shallow inner model is easier to optimise than a
    deep one. Those findings are adopted here rather than re-derived; the ConvGRU slot is
    already convolutional, so the shape is right.

    ViT3's reported inner LR of ~1.0 is NOT adopted, and an earlier version of this
    docstring wrongly claimed it was. The inner loss here is mean-reduced, so `inner_lr=1.0`
    corresponds to a sum-reduction LR of 3.06e-05 at decode4/HD -- the two numbers share a
    name and nothing else, and ViT3's reduction convention is unstated. Measured
    2026-09-25: the inner loop is stable at 1.0 and DIVERGES at 10 (max|dW| goes NaN),
    because the per-frame update is small but compounds over 100 frames with no decay.
    Measured 2026-10-11: lr 3 already diverges over 100 frames (max|dW| 1.5e21 on replaced
    features, NaN on the ConvGRU's output). Hence the drift guard, `max_drift`.
    `inner_lr` must be tuned against SAD/dtSSD, never against the inner reconstruction
    loss, and the tuned value must be recorded with its reduction convention.

WHAT IT DELIBERATELY DOES NOT DO
    No causal masking over a raster scan, and no `tril` intra-chunk term. Raster-order
    causality on a 2D feature grid is arbitrary -- it would forbid pixel (r,c) from
    attending below-right -- and the tril term is what keeps the reference TTT dual form
    quadratic in HW. The temporal recurrence supplies causality; within a frame the
    inner loop sees the whole grid at once. That makes this a "large chunk" update in
    LaCT's (arXiv 2505.23884) sense: one chunk = one frame.

THE SIX ARMS OF RQ3
    Arms 1-4 are backbone/config level. Arms 5 and 6 are this module's ablation flags,
    and they exist so the result is falsifiable rather than merely positive:

      inner_lr = 0.0          fast weights frozen at init. Reports a LOWER BOUND only.
                              Per arXiv 2602.21204 this is NOT a functional parameter
                              match: freezing at init removes the input-dependent mixing
                              operator that paper shows is doing the work, so beating it
                              is the predicted outcome with zero adaptation occurring.
      inner_ascent = True     gradient ASCENT instead of descent. 2602.21204 reports
                              ascent preserves or improves downstream quality for the
                              TTT-Linear family. If matting behaves the same way, the
                              adaptation story is dead and this flag is how you find out.
      shuffle_targets = True  inner targets permuted across spatial positions within the
                              frame, destroying the per-pixel key->value correspondence
                              while keeping the compute and v's statistics.
      gate_bias_init          large negative closes the gate at init, so the layer starts
                              as an identity pass-through and cannot "not degrade" by
                              accident (the RQ1 triviality Red identified).

STATUS
    Written against the RVM source, NEVER EXECUTED -- no PyTorch in the container where
    this was authored. `selftest.py` covers shape parity, 4D/5D handling, state
    persistence, and inner-loss behaviour. Run it before anything else.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TTTConvGRU(nn.Module):
    """Drop-in replacement for RVM's ConvGRU with a test-time-trained fast-weight state.

    Args:
        channels: feature width. RVM passes C//2 (only half the channels enter the
            recurrent path), so pass exactly what ConvGRU would have received.
        inner_dim: width of the inner reconstruction space. Defaults to channels.
        inner_kernel: spatial extent of the inner model. 1 gives the TTT-Linear analogue
            (a per-sample d x d matrix); 3 gives ViT3's convolutional inner model.
        inner_lr: base learning rate of the inner loop. Set 0.0 for the frozen control.
        learn_inner_lr: if True the inner LR is data-dependent (a learned gate on the
            input), which is the Titans-style refinement. Off by default: one fewer
            moving part while the mechanism is being validated.
        inner_steps: inner gradient steps per frame. Keep at 1. 2602.21204 reports more
            steps lower the fitting loss while DEGRADING downstream quality, so tune this
            against SAD/dtSSD and never against the reconstruction loss.
        loss: 'mse' or 'huber'. Not 'l1' -- see the ViT3 note above.
        inner_ascent, shuffle_targets: ablation switches, see module docstring.
        gate_bias_init: initial bias of the output gate. -4.0 starts nearly closed.
        max_drift: divergence guard (tasks.md 2026-10-11). After each inner step, per
            sample, a non-finite update is skipped, and a drift ||(w - w0, b - b0)|| above
            max_drift * ||w0|| is projected back onto that radius. Samples it does not touch
            are bit-identical to running without it. None turns it off.
    """

    def __init__(
        self,
        channels: int,
        inner_dim: Optional[int] = None,
        inner_kernel: int = 3,
        inner_lr: float = 1.0,
        learn_inner_lr: bool = False,
        inner_steps: int = 1,
        loss: str = "mse",
        inner_ascent: bool = False,
        shuffle_targets: bool = False,
        gate_bias_init: float = -4.0,
        detach_state: bool = True,
        max_drift: Optional[float] = 1.0,
    ) -> None:
        super().__init__()
        if loss not in ("mse", "huber"):
            raise ValueError(f"loss must be 'mse' or 'huber', got {loss!r}")
        if inner_kernel % 2 != 1:
            raise ValueError("inner_kernel must be odd so padding preserves resolution")

        self.channels = channels
        self.d = inner_dim or channels
        self.k = inner_kernel
        self.pad = inner_kernel // 2
        self.inner_lr = float(inner_lr)
        self.inner_steps = int(inner_steps)
        self.loss_type = loss
        self.inner_ascent = bool(inner_ascent)
        self.shuffle_targets = bool(shuffle_targets)
        self.detach_state = bool(detach_state)
        self.max_drift = None if max_drift is None else float(max_drift)
        self._guard_counts: Optional[Tensor] = None   # [clipped, skipped] sample-frames

        # Outer-loop parameters: the three learned views. These are what training updates.
        self.theta_k = nn.Conv2d(channels, self.d, 1, bias=False)
        self.theta_v = nn.Conv2d(channels, self.d, 1, bias=False)
        self.theta_q = nn.Conv2d(channels, self.d, 1, bias=False)

        # Initial fast weights, learned in the outer loop, broadcast per sample at reset.
        self.w0 = nn.Parameter(torch.zeros(self.d, self.d, self.k, self.k))
        nn.init.dirac_(self.w0)  # start as identity: the layer begins as a pass-through
        self.b0 = nn.Parameter(torch.zeros(self.d))

        self.norm = nn.GroupNorm(1, self.d)
        self.out_proj = nn.Conv2d(self.d, channels, 1)
        # Zero-init the residual branch's last layer, as adapters conventionally do. With
        # it the branch output is exactly zero at init, so THIS MODULE is an exact identity
        # on its input whatever the gate does. The network is therefore bit-identical to
        # stock only at the additive graft points (`decode4_add` etc.), whose input is the
        # pretrained ConvGRU's output. The replacement points (`decode4` etc.) remove that
        # ConvGRU, so at init they are stock minus a ConvGRU (ADDENDUM 37).
        #
        # This is not a refinement. Measured 2026-09-25: with out_proj at default random
        # init and gate_bias_init=-4.0, sigmoid(-4) = 1.8% of a RANDOM projection reaches
        # decode4's recurrent path, and stock RVM's MAD went 4.63 -> 10.51 (+127%) with the
        # inner loop provably off (max|dW| = 0). Three things follow from zeroing it:
        # training starts from a true identity, "cannot degrade by accident" becomes exact
        # rather than approximate, and inner_lr=0 becomes a real control instead of a
        # +127% confound. (ADDENDUM 37 corrects the attribution: most of that +127% was the
        # ConvGRU removal that replacement causes, not the random projection.)
        #
        # Consequence to know when training: because d(out)/d(y) = out_proj.weight = 0 at
        # init, ONLY out_proj receives gradient on the first step -- theta_*, w0 and norm
        # all see exactly zero. Training bootstraps from there once out_proj moves off
        # zero, which is the same mechanism LoRA relies on by zeroing one of its two
        # matrices. It also makes selftest.py's "outer-loop parameters receive gradients"
        # check pass vacuously at init: the gradients are zero, which is finite and
        # not-None. That check is now a smoke test, not evidence of learnability.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        # Gated residual onto the frozen backbone, as in One-Minute-Video-TTT and ViT3.
        self.gate = nn.Conv2d(channels * 2, channels, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, gate_bias_init)

        self.lr_gate = nn.Conv2d(channels, 1, 1) if learn_inner_lr else None
        if self.lr_gate is not None:
            nn.init.zeros_(self.lr_gate.weight)
            nn.init.zeros_(self.lr_gate.bias)

    # -- inner model ---------------------------------------------------------------
    def _apply_fast(self, z: Tensor, w: Tensor, b: Tensor) -> Tensor:
        """Apply per-sample fast weights.

        z: (B, d, H, W)   w: (B, d, d, k, k)   b: (B, d)
        Grouped convolution is the standard trick for per-sample kernels: fold the batch
        into channels and use groups=B.
        """
        bsz, d, h, wid = z.shape
        z = z.reshape(1, bsz * d, h, wid)
        wf = w.reshape(bsz * d, d, self.k, self.k)
        bf = b.reshape(bsz * d)
        out = F.conv2d(z, wf, bf, padding=self.pad, groups=bsz)
        return out.reshape(bsz, d, h, wid)

    def _inner_loss(self, pred: Tensor, target: Tensor) -> Tensor:
        if self.loss_type == "mse":
            return F.mse_loss(pred, target)
        return F.huber_loss(pred, target)

    def _init_state(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        bsz = x.shape[0]
        w = self.w0.unsqueeze(0).expand(bsz, -1, -1, -1, -1).contiguous()
        b = self.b0.unsqueeze(0).expand(bsz, -1).contiguous()
        return w, b

    # -- divergence guard ----------------------------------------------------------
    def _guard(self, w_prev: Tensor, b_prev: Tensor, w: Tensor, b: Tensor):
        """Per sample: skip a non-finite update (keep w_prev, b_prev), and project a drift
        from (w0, b0) larger than max_drift * ||w0|| back onto that radius. Selection is by
        torch.where, so untouched samples keep their exact values. The norms are taken in
        float64 so a finite 1e20-sized weight cannot overflow its own norm."""
        w0, b0 = self.w0.unsqueeze(0), self.b0.unsqueeze(0)
        dw, db = w - w0, b - b0
        with torch.no_grad():
            finite = torch.isfinite(w).flatten(1).all(1) & torch.isfinite(b).flatten(1).all(1)
            drift = torch.sqrt(dw.detach().double().pow(2).flatten(1).sum(1)
                               + db.detach().double().pow(2).flatten(1).sum(1))
            radius = self.max_drift * self.w0.detach().double().norm()
            clip = finite & (drift > radius)
            scale = torch.where(clip, radius / drift.clamp_min(1e-30),
                                torch.ones_like(drift)).to(w.dtype)
            counts = torch.stack([clip.sum(), (~finite).sum()])
            self._guard_counts = (counts if self._guard_counts is None
                                  else self._guard_counts + counts)
        w = torch.where(clip.view(-1, 1, 1, 1, 1), w0 + dw * scale.view(-1, 1, 1, 1, 1), w)
        b = torch.where(clip.view(-1, 1), b0 + db * scale.view(-1, 1), b)
        w = torch.where(finite.view(-1, 1, 1, 1, 1), w, w_prev)
        b = torch.where(finite.view(-1, 1), b, b_prev)
        return w, b

    def guard_report(self) -> dict:
        """Sample-frames the guard has clipped / skipped since this module was built."""
        c = [0, 0] if self._guard_counts is None else self._guard_counts.tolist()
        return {"clipped": int(c[0]), "skipped": int(c[1])}

    # -- single frame --------------------------------------------------------------
    def forward_single_frame(self, x: Tensor, state) -> Tuple[Tensor, tuple]:
        if state is None:
            state = self._init_state(x)
        w, b = state

        k = self.theta_k(x)
        v = self.theta_v(x)
        q = self.theta_q(x)

        if self.shuffle_targets:
            # One spatial permutation for all channels and samples: breaks the per-pixel
            # key->value pairing, keeps v's statistics. The earlier batch shuffle was a no-op
            # at batch 1, which is how evaluation runs (tasks.md 2026-10-11, Stage 2).
            flat = v.flatten(2)
            v = flat[..., torch.randperm(flat.shape[-1], device=v.device)].view_as(v)

        lr = self.inner_lr
        if self.lr_gate is not None:
            lr = lr * torch.sigmoid(self.lr_gate(x).mean(dim=(1, 2, 3))).view(-1, 1, 1, 1, 1)

        if self.inner_lr != 0.0:
            # The inner step needs autograd even at inference time. RVM's inference
            # scripts wrap the forward in no_grad; enable_grad re-opens it locally.
            # NOTE: torch.inference_mode() is NOT compatible -- tensors created under it
            # cannot participate in autograd. Use no_grad at the call site, or clone.
            # `self.training` alone is not enough. A module left in train mode but called
            # under no_grad (which is exactly what `graft` used to produce) would take the
            # `w_ = w` branch, and `w` -- built under no_grad -- carries no grad_fn, so
            # autograd.grad raises "element 0 of tensors does not require grad". Gate on
            # the ambient grad mode as well so the detach branch covers that case.
            create_graph = self.training and torch.is_grad_enabled()
            for _ in range(self.inner_steps):
                w_prev, b_prev = w, b
                with torch.enable_grad():
                    w_ = w.detach().requires_grad_(True) if not create_graph else w
                    b_ = b.detach().requires_grad_(True) if not create_graph else b
                    pred = self._apply_fast(k, w_, b_)
                    loss = self._inner_loss(pred, v)
                    gw, gb = torch.autograd.grad(loss, (w_, b_), create_graph=create_graph)
                sign = 1.0 if self.inner_ascent else -1.0
                w = w_ + sign * lr * gw if not isinstance(lr, Tensor) else w_ + sign * lr * gw
                b = b_ + sign * (lr if not isinstance(lr, Tensor) else lr.view(-1, 1)) * gb
                if self.max_drift is not None:
                    w, b = self._guard(w_prev, b_prev, w, b)

        y = self._apply_fast(q, w, b)
        y = self.out_proj(F.gelu(self.norm(y)))

        g = torch.sigmoid(self.gate(torch.cat([x, y], dim=1)))
        out = x + g * y

        if self.detach_state and not self.training:
            w = w.detach()
            b = b.detach()
        return out, (w, b)

    # -- time series ---------------------------------------------------------------
    def forward_time_series(self, x: Tensor, state) -> Tuple[Tensor, tuple]:
        outs = []
        for xt in x.unbind(dim=1):
            ot, state = self.forward_single_frame(xt, state)
            outs.append(ot)
        return torch.stack(outs, dim=1), state

    def forward(self, x: Tensor, h=None):
        """Signature-compatible with RVM's ConvGRU: (x, h) -> (out, h).

        `h` is the fast-weight state tuple (w, b), not an activation tensor. RVM only
        ever passes it straight back in, so the type change is invisible to the decoder.
        """
        if x.ndim == 5:
            return self.forward_time_series(x, h)
        return self.forward_single_frame(x, h)

    def extra_repr(self) -> str:
        return (f"channels={self.channels}, d={self.d}, k={self.k}, "
                f"inner_lr={self.inner_lr}, steps={self.inner_steps}, "
                f"ascent={self.inner_ascent}, shuffle={self.shuffle_targets}, "
                f"max_drift={self.max_drift}")


# ----------------------------------------------------------------------------------
# grafting
# ----------------------------------------------------------------------------------

class TTTResidualGRU(nn.Module):
    """RVM's pretrained ConvGRU with a TTT branch ADDED on its output, not in its place.

        h_out, h_last = gru(x, h_prev)      # stock ConvGRU, unchanged
        out, s = ttt(h_out, s_prev)         # out = h_out + g * y(h_out)

    The ConvGRU recurs on its own `h_last`, so its per-pixel memory is exactly stock's;
    only the features passed on to the decoder change. With `out_proj` zeroed, `out` equals
    `h_out` exactly at init, so the network is bit-identical to stock. This is the gated
    residual of One-Minute Video (`X + tanh(a) * TTT(X)`) and FlashDepth (zero-init output).
    The state is the pair (ConvGRU h, TTT (w, b)); RVM only passes it back in.
    """

    def __init__(self, gru: nn.Module, ttt: "TTTConvGRU") -> None:
        super().__init__()
        self.gru = gru
        self.ttt = ttt
        self.channels = ttt.channels

    def forward(self, x: Tensor, state=None):
        h_prev, s_prev = (None, None) if state is None else state
        h_out, h_last = self.gru(x, h_prev)   # RVM's ConvGRU: 4D/5D, h None -> zeros
        out, s = self.ttt(h_out, s_prev)
        return out, (h_last, s)


GRAFT_POINTS = {
    # name -> (attribute path on MattingNetwork, ConvGRU channel count for mobilenetv3)
    # Each name also has an additive form, `<name>_add`: keep the ConvGRU, add TTT after it.
    "decode4": ("decoder.decode4.gru", 64),
    "decode3": ("decoder.decode3.gru", 40),
    "decode2": ("decoder.decode2.gru", 20),
    "decode1": ("decoder.decode1.gru", 16),
}


def graft(model: nn.Module, where: str = "decode4", **kwargs) -> TTTConvGRU:
    """Graft a TTTConvGRU at one of RVM's ConvGRUs, in place.

    `decode4` REPLACES the ConvGRU (its pretrained memory is removed). `decode4_add` keeps
    it and adds the TTT layer on its output through `TTTResidualGRU` (bit-identical to stock
    at init). Either way the INNER TTTConvGRU is returned, so callers that train, load or
    hook it work unchanged for both forms.

    Grafting `decode4` first is deliberate: it holds 221,376 of the decoder's 343,428
    recurrent parameters (64%) at the smallest spatial footprint (17x30 at HD with
    downsample_ratio 0.25), so the per-frame backward pass is ~64x cheaper in spatial
    positions than at decode1 (135x240).

    `decode4_inplace` is option (C), in `ttt_inplace.py`: the ConvGRU's own weights adapt
    at test time, and the returned module is the adaptation head (tasks.md 2026-10-18).

    Returns the new TTTConvGRU so the caller can train, inspect or log it.
    """
    if where.endswith("_pixel"):              # option (D), tasks.md 2026-10-20
        try:
            from .ttt_perpixel import graft_perpixel
        except ImportError:                    # imported as a top-level module (selftest)
            from ttt_perpixel import graft_perpixel
        return graft_perpixel(model, where[:-len("_pixel")], GRAFT_POINTS, **kwargs)
    if where.endswith("_inplace"):
        try:
            from .ttt_inplace import graft_inplace
        except ImportError:                    # imported as a top-level module (selftest)
            from ttt_inplace import graft_inplace
        return graft_inplace(model, where[:-len("_inplace")], GRAFT_POINTS, **kwargs)
    add = where.endswith("_add")
    base = where[:-len("_add")] if add else where
    if base not in GRAFT_POINTS:
        choices = [f"{k}{s}" for k in GRAFT_POINTS for s in ("", "_add", "_inplace", "_pixel")]
        raise KeyError(f"unknown graft point {where!r}; choose from {choices}")
    path, default_ch = GRAFT_POINTS[base]

    parent = model
    parts = path.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    old = getattr(parent, parts[-1])

    channels = getattr(old, "channels", default_ch)
    if channels != default_ch:
        print(f"[graft] note: {where} has {channels} channels, expected {default_ch} "
              f"(resnet50 variant?)")

    new = TTTConvGRU(channels=channels, **kwargs)
    # nn.Module defaults to train mode, so a fresh module grafted into an .eval() network
    # would silently be the only training-mode submodule in it. Inherit the mode.
    new.train(old.training)
    new = new.to(next(old.parameters()).device, next(old.parameters()).dtype)
    if add:
        wrapper = TTTResidualGRU(old, new)
        wrapper.train(old.training)
        setattr(parent, parts[-1], wrapper)
        print(f"[graft] {path}: ConvGRU({channels}) KEPT, + {new} added on its output")
    else:
        setattr(parent, parts[-1], new)
        print(f"[graft] {path}: ConvGRU({channels}) REPLACED by {new}")
    return new


ARMS = {
    # RQ3's six arms. Arms 1, 3 and 4 do not involve this module.
    "arm2_ttt":            dict(inner_lr=1.0, inner_ascent=False, shuffle_targets=False),
    "arm5_indist":         dict(inner_lr=1.0, inner_ascent=False, shuffle_targets=False),
    "arm6_ascent":         dict(inner_lr=1.0, inner_ascent=True,  shuffle_targets=False),
    "arm6_shuffled":       dict(inner_lr=1.0, inner_ascent=False, shuffle_targets=True),
    "control_frozen":      dict(inner_lr=0.0),
}
