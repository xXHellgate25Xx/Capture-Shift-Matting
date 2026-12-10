"""Option (D): a per-pixel TTT layer beside RVM's decode4 ConvGRU (tasks.md 2026-10-20, PLAN D).

WHAT THIS IS
    Every pixel p of the decode4 map gets its own fast-weight matrix W_p (C x d, per video),
    starting at exactly 0 and updated once per frame from that pixel's own stream. This is
    TTT-Linear run along the time axis at each pixel, beside the ConvGRU's per-pixel state:

        k_t = theta_K(h_{t-1})      q_t = theta_Q(h_t)      v_t = theta_V(x_t)     (1x1 convs)
        W_p <- W_p - eta * (W_p k_p - v_p) k_p^T / (||k_p||^2 + eps)        (normalised, NLMS)
        out_t = h_t + out_proj(W_t q_t)                                     (out_proj: no bias)

    The memory of frame t-1 must predict this frame's GRU input features, pixel by pixel.
    The ConvGRU itself runs exactly as pretrained; its own recurrence never sees the TTT
    output, so RVM's memory is untouched.

THE PROPERTY THE DESIGN EXISTS FOR
    W_0 = 0 is fixed, not learned, and out_proj has no bias. At eta = 0, W stays 0, so the
    output is h_t + 0, exactly stock however the views are trained: the capacity arm is
    stock by construction (as for option C). Every arm whose update is zero is stock too.
    With W = 0 the first step is pure target (+eta v k^T / ||k||^2); there is no
    target-free drive, which is what undid option C (tasks.md 2026-10-20, zero-target arm).

    The NLMS step makes eta scale-free (stable for 0 < eta < 2): one step at eta = 1 on a
    single pixel gives W k = v exactly.

LAYOUT (the InPlaceTTTGRU pattern)
    `PerPixelTTTGRU` is registered at decoder.decode4.gru and holds the frozen ConvGRU plus a
    `PixelHead` (views, out_proj, flags, guard, counters). `graft_perpixel` returns the HEAD,
    so train_ttt.build_model trains only the views and out_proj. State: (h, W), W of shape
    (B, H*W, C, d).

CONTROLS
    inner_lr = 0        stock exactly.
    inner_ascent        the step's sign flipped (sabotage).
    shuffle_targets     v spatially permuted, one permutation per frame (sabotage).
    stats_targets       v = per-channel spatial mean (statistics only).
    zero_targets        v = 0: no update ever, so exactly stock (a wiring check).
    random_direction    each pixel's step replaced by a random direction of the same
                        Frobenius norm (does any same-size update help?).
    max_norm            guard: skip non-finite steps per sample; cap ||W_p||_F at max_norm.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn


class PixelHead(nn.Module):
    """The outer-trained part (views and out_proj) and the switches."""

    def __init__(self, channels: int, d: int = 32, inner_lr: float = 0.5,
                 inner_ascent: bool = False, shuffle_targets: bool = False,
                 stats_targets: bool = False, zero_targets: bool = False,
                 random_direction: bool = False, max_norm: Optional[float] = 10.0,
                 eps: float = 1e-6) -> None:
        super().__init__()
        if sum(map(bool, (shuffle_targets, stats_targets, zero_targets))) > 1:
            raise ValueError("shuffle_targets, stats_targets and zero_targets are separate controls")
        self.channels, self.d = channels, d
        self.inner_lr = float(inner_lr)
        self.inner_ascent = bool(inner_ascent)
        self.shuffle_targets = bool(shuffle_targets)
        self.stats_targets = bool(stats_targets)
        self.zero_targets = bool(zero_targets)
        self.random_direction = bool(random_direction)
        self.max_norm = None if max_norm is None else float(max_norm)
        self.eps = float(eps)
        self.theta_K = nn.Conv2d(channels, d, 1, bias=False)
        self.theta_Q = nn.Conv2d(channels, d, 1, bias=False)
        self.theta_V = nn.Conv2d(channels, channels, 1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.out_proj.weight)          # bootstraps like option B's out_proj
        self._guard_counts: Optional[Tensor] = None   # [capped pixel-frames, skipped samples]
        self._stepper = []                            # [wrapper], kept out of the registry

    @property
    def stepper(self) -> "PerPixelTTTGRU":
        return self._stepper[0]

    def target(self, v: Tensor) -> Tensor:
        """v: (B, C, H, W) -> the value the memory must predict, after the controls."""
        if self.zero_targets:
            return torch.zeros_like(v)
        if self.stats_targets:
            return v.mean(dim=(2, 3), keepdim=True).expand_as(v)
        if self.shuffle_targets:
            flat = v.flatten(2)
            return flat[..., torch.randperm(flat.shape[-1], device=v.device)].view_as(v)
        return v

    def count(self, capped: Tensor, skipped: Tensor) -> None:
        c = torch.stack([capped.sum(), skipped.sum()])
        self._guard_counts = c if self._guard_counts is None else self._guard_counts + c

    def guard_report(self) -> dict:
        c = [0, 0] if self._guard_counts is None else self._guard_counts.tolist()
        return {"clipped": int(c[0]), "skipped": int(c[1])}

    def state_stats(self, before, after) -> Tuple[Optional[float], float]:
        """(max|W_after - W_before|, max per-pixel ||W_p||_F). W_0 = 0, so the second is an
        absolute norm, not option C's drift relative to pretrained weights."""
        w_a = after[1].detach()
        d = None if before is None else float((w_a - before[1].detach()).abs().max())
        return d, float(w_a.flatten(2).norm(dim=2).max())

    def extra_repr(self) -> str:
        return (f"channels={self.channels}, d={self.d}, inner_lr={self.inner_lr}, "
                f"ascent={self.inner_ascent}, shuffle={self.shuffle_targets}, "
                f"stats={self.stats_targets}, zero={self.zero_targets}, "
                f"random={self.random_direction}, max_norm={self.max_norm}")


def _pix(t: Tensor) -> Tensor:
    """(B, C, H, W) -> (B, H*W, C)."""
    return t.flatten(2).transpose(1, 2)


class PerPixelTTTGRU(nn.Module):
    """RVM's ConvGRU, unchanged, plus a per-pixel fast-weight memory added on its output."""

    def __init__(self, gru: nn.Module, head: PixelHead) -> None:
        super().__init__()
        self.gru = gru
        self.head = head
        self.channels = gru.channels
        head._stepper.append(self)

    def _step_w(self, w: Tensor, h_prev: Tensor, x: Tensor) -> Tensor:
        hd = self.head
        k = _pix(hd.theta_K(h_prev))                                  # (B, P, d)
        v = _pix(hd.target(hd.theta_V(x)))                            # (B, P, C)
        err = torch.einsum("bpcd,bpd->bpc", w, k) - v
        g = torch.einsum("bpc,bpd->bpcd", err, k) / (k.pow(2).sum(-1) + hd.eps)[..., None, None]
        if hd.random_direction:
            r = torch.randn_like(g)
            gn, rn = g.flatten(2).norm(dim=2), r.flatten(2).norm(dim=2)
            g = r * (gn / rn.clamp_min(1e-30))[..., None, None]
        sign = 1.0 if hd.inner_ascent else -1.0
        new = w + sign * hd.inner_lr * g
        with torch.no_grad():
            finite = torch.isfinite(new).flatten(1).all(1)                       # (B,)
            norm = new.detach().flatten(2).norm(dim=2)                           # (B, P)
            cap = (torch.full_like(norm, float("inf")) if hd.max_norm is None
                   else torch.full_like(norm, hd.max_norm))
            over = finite[:, None] & (norm > cap)
            scale = torch.where(over, cap / norm.clamp_min(1e-30), torch.ones_like(norm))
            hd.count(over, ~finite)
        new = torch.where(over[..., None, None], new * scale[..., None, None], new)
        return torch.where(finite[:, None, None, None], new, w)

    def forward_single_frame(self, x: Tensor, state):
        hd = self.head
        if state is None:
            h = torch.zeros_like(x)
            b, c, hh, ww = x.shape
            w = torch.zeros(b, hh * ww, c, hd.d, device=x.device, dtype=x.dtype)
        else:
            h, w = state
        if hd.inner_lr != 0.0:
            if not (hd.training and torch.is_grad_enabled()):
                w = w.detach()
            w = self._step_w(w, h.detach(), x.detach())
            if not hd.training:
                w = w.detach()
        h_new, _ = self.gru(x, h)                                      # stock ConvGRU step
        b, c, hh, ww = h_new.shape
        y = torch.einsum("bpcd,bpd->bpc", w, _pix(hd.theta_Q(h_new.detach())))
        y = y.transpose(1, 2).reshape(b, c, hh, ww)
        return h_new + hd.out_proj(y), (h_new, w)

    def forward_time_series(self, x: Tensor, state):
        outs = []
        for xt in x.unbind(dim=1):
            ot, state = self.forward_single_frame(xt, state)
            outs.append(ot)
        return torch.stack(outs, dim=1), state

    def forward(self, x: Tensor, state=None):
        if x.ndim == 5:
            return self.forward_time_series(x, state)
        return self.forward_single_frame(x, state)


def graft_perpixel(model: nn.Module, base: str, graft_points: dict, **kwargs) -> PixelHead:
    """Wrap one of RVM's ConvGRUs in PerPixelTTTGRU, in place. Returns the head."""
    if base not in graft_points:
        raise KeyError(f"unknown graft point {base!r}_pixel; choose from "
                       f"{[k + '_pixel' for k in graft_points]}")
    path, _ = graft_points[base]
    parent = model
    parts = path.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    old = getattr(parent, parts[-1])
    ref = next(old.parameters())
    head = PixelHead(old.channels, **kwargs).to(ref.device, ref.dtype)
    head.train(old.training)
    wrapper = PerPixelTTTGRU(old, head)
    wrapper.train(old.training)
    setattr(parent, parts[-1], wrapper)
    print(f"[graft] {path}: ConvGRU({old.channels}) KEPT, + per-pixel TTT memory; {head}")
    return head
