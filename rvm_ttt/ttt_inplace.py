"""Option (C): RVM's own decode4 ConvGRU adapts its convolution weights at test time.

WHAT THIS IS (tasks.md 2026-10-18, "PLAN: Option (C)")
    The pretrained ConvGRU keeps its per-pixel state h. Its two convolutions (`ih`: gates
    r, z; `hh`: candidate) run with weights W_pre + dW_t, where dW_t is per video, starts at
    exactly 0, and takes one self-supervised gradient step per frame:

        dW_t = dW_{t-1} - lr * grad_dW  l_t,      l_t = mean || P(h_{t-1}) - x_t ||^2

    The memory from frame t-1 must predict this frame's GRU input features. The gradient
    reaches dW through the one GRU step that produced h_{t-1} (h_{t-2} detached), and the
    update is applied before h_t is computed, so frame t already uses dW_t.

THE PROPERTY THE DESIGN EXISTS FOR
    Every outer-trained parameter -- the prediction head P -- lives only in the inner loss,
    never in the forward path. With lr = 0, dW stays 0 and the network is exactly stock RVM.
    Any change in alpha can therefore only come from the test-time updates. Option (B) could
    not separate its trained layer's capacity (~4.5 points) from adaptation (~1 point).

LAYOUT (the TTTResidualGRU pattern)
    `InPlaceTTTGRU` is registered at decoder.decode4.gru and holds the frozen ConvGRU plus an
    `AdaptationHead` (P, flags, guard, counters). `graft_inplace` returns the HEAD, so
    train_ttt.build_model makes only P trainable and checkpoints hold P only. The recurrent
    state is (h, dW, prev), where dW is a 4-tuple (W_ih, b_ih, W_hh, b_hh), batch first, and
    prev = (x_{t-1}, h_{t-2}) is what the inner step needs to recompute h_{t-1}.

CONTROLS
    inner_lr = 0        stock RVM exactly (the "capacity" arm of run_arms.py is stock here).
    inner_ascent        gradient ascent instead of descent (sabotage).
    shuffle_targets     x_t spatially permuted in the loss, one permutation per frame
                        (sabotage: destroys the per-pixel prediction target).
    zero_targets        target = 0: only ||P(h)||^2 is left (control, 2026-10-20 (i): the
                        target-independent part of the MSE gradient, shared by every arm).
    loss_kind           "mse" (C) or "corr" (C2, 2026-10-20 (ii)): -<P~, x~>/(|P~||x~|), with ~
                        per-channel spatial centring. It has no target-free term, and stats /
                        zero targets give exactly zero gradient under it.
    stats_targets       x_t replaced in the loss by its per-channel spatial mean, broadcast
                        (control, 2026-10-20 Step 0a: only the frame's feature statistics
                        are left to match; tests whether C's gain is statistics alignment).
    random_direction    each step's gradient replaced by a random direction of the same
                        per-sample norm (control, 2026-10-20: does any same-size update help?).
    max_drift           guard: skip non-finite steps; project ||dW|| onto
                        max_drift * ||W_pre|| per sample. Inactive steps are untouched.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AdaptationHead(nn.Module):
    """The only outer-trained part: the inner loss's prediction head P, and the switches."""

    def __init__(self, channels: int, inner_lr: float = 1.0, inner_ascent: bool = False,
                 shuffle_targets: bool = False, max_drift: Optional[float] = 1.0,
                 kernel: int = 3, stats_targets: bool = False, zero_targets: bool = False,
                 loss_kind: str = "mse", random_direction: bool = False) -> None:
        super().__init__()
        self.random_direction = bool(random_direction)
        if sum(map(bool, (shuffle_targets, stats_targets, zero_targets))) > 1:
            raise ValueError("shuffle_targets, stats_targets and zero_targets are separate controls")
        if loss_kind not in ("mse", "corr"):
            raise ValueError(f"loss_kind must be 'mse' or 'corr', not {loss_kind!r}")
        self.loss_kind = loss_kind
        self.zero_targets = bool(zero_targets)
        self.channels = channels
        self.inner_lr = float(inner_lr)
        self.inner_ascent = bool(inner_ascent)
        self.shuffle_targets = bool(shuffle_targets)
        self.stats_targets = bool(stats_targets)
        self.max_drift = None if max_drift is None else float(max_drift)
        self.P = nn.Conv2d(channels, channels, kernel, padding=kernel // 2)
        self._guard_counts: Optional[Tensor] = None   # [clipped, skipped] sample-frames
        self._stepper = []                            # [wrapper], kept out of the registry

    @property
    def stepper(self) -> "InPlaceTTTGRU":
        """The module whose forward_single_frame steps the GRU (for DeltaRecorder)."""
        return self._stepper[0]

    def inner_loss(self, h_prev: Tensor, x: Tensor) -> Tensor:
        target = x
        if self.stats_targets:
            target = x.mean(dim=(2, 3), keepdim=True).expand_as(x)
        elif self.zero_targets:
            target = torch.zeros_like(x)
        elif self.shuffle_targets:
            flat = x.flatten(2)
            target = flat[..., torch.randperm(flat.shape[-1], device=x.device)].view_as(x)
        if self.loss_kind == "corr":
            p = self.P(h_prev)
            p = (p - p.mean(dim=(2, 3), keepdim=True)).flatten(1)
            t = (target - target.mean(dim=(2, 3), keepdim=True)).flatten(1)
            if self.stats_targets or self.zero_targets:    # exactly 0 after centring; force
                t = torch.zeros_like(t)                     # it, so float rounding cannot leak
            num = (p * t).sum(1)
            return -(num / (p.norm(dim=1) * t.norm(dim=1)).clamp_min(1e-12)).mean()
        return F.mse_loss(self.P(h_prev), target)

    def count(self, clipped: Tensor, skipped: Tensor) -> None:
        c = torch.stack([clipped.sum(), skipped.sum()])
        self._guard_counts = c if self._guard_counts is None else self._guard_counts + c

    def guard_report(self) -> dict:
        c = [0, 0] if self._guard_counts is None else self._guard_counts.tolist()
        return {"clipped": int(c[0]), "skipped": int(c[1])}

    def state_stats(self, before, after) -> Tuple[Optional[float], float]:
        """(max|dW_after - dW_before|, max over the batch of ||dW|| / ||W_pre||)."""
        dw_b = None if before is None else before[1]
        dw_a = after[1]
        d = None if dw_b is None else max(float((a - b).abs().max()) for a, b in zip(dw_a, dw_b))
        drift = (_sq_norm(dw_a).sqrt() / self.stepper.w_pre_norm()).max()
        return d, float(drift)

    def extra_repr(self) -> str:
        return (f"channels={self.channels}, inner_lr={self.inner_lr}, "
                f"ascent={self.inner_ascent}, shuffle={self.shuffle_targets}, "
                f"stats={self.stats_targets}, zero={self.zero_targets}, "
                f"loss={self.loss_kind}, random={self.random_direction}, "
                f"max_drift={self.max_drift}")


def _sq_norm(parts) -> Tensor:
    """Per-sample squared norm over a tuple of batch-first tensors, in float64."""
    return sum(p.detach().double().pow(2).flatten(1).sum(1) for p in parts)


class InPlaceTTTGRU(nn.Module):
    """RVM's ConvGRU with weights W_pre + dW, dW adapted per frame by the head's loss."""

    def __init__(self, gru: nn.Module, head: AdaptationHead) -> None:
        super().__init__()
        self.gru = gru
        self.head = head
        self.channels = gru.channels
        self.pad = gru.ih[0].padding
        head._stepper.append(self)

    def w_pre(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        ih, hh = self.gru.ih[0], self.gru.hh[0]
        return ih.weight, ih.bias, hh.weight, hh.bias

    def w_pre_norm(self) -> Tensor:
        return torch.sqrt(sum(p.detach().double().pow(2).sum() for p in self.w_pre()))

    def _conv(self, x: Tensor, w: Tensor, b: Tensor, dw: Tensor, db: Tensor) -> Tensor:
        bsz = x.shape[0]
        if bsz == 1:                          # W + 0 == W bitwise, so dW = 0 is exactly stock
            return F.conv2d(x, w + dw[0], b + db[0], padding=self.pad)
        o, i, kh, kw = w.shape
        wb = (w.unsqueeze(0) + dw).reshape(bsz * o, i, kh, kw)
        h, wd = x.shape[-2:]
        out = F.conv2d(x.reshape(1, bsz * i, h, wd), wb, (b.unsqueeze(0) + db).reshape(-1),
                       padding=self.pad, groups=bsz)
        return out.reshape(bsz, o, h, wd)

    def _step(self, x: Tensor, h: Tensor, dw) -> Tensor:
        """One ConvGRU step, identical to RVM's ConvGRU.forward_single_frame at dW = 0."""
        w_ih, b_ih, w_hh, b_hh = self.w_pre()
        r, z = torch.sigmoid(self._conv(torch.cat([x, h], 1), w_ih, b_ih, dw[0], dw[1])) \
            .split(self.channels, dim=1)
        c = torch.tanh(self._conv(torch.cat([x, r * h], 1), w_hh, b_hh, dw[2], dw[3]))
        return (1 - z) * h + z * c

    def _guard(self, prev, new):
        hd = self.head
        with torch.no_grad():
            finite = torch.stack([torch.isfinite(p).flatten(1).all(1) for p in new]).all(0)
            drift = _sq_norm(new).sqrt()
            radius = hd.max_drift * self.w_pre_norm()
            clip = finite & (drift > radius)
            scale = torch.where(clip, radius / drift.clamp_min(1e-30),
                                torch.ones_like(drift)).to(new[0].dtype)
            hd.count(clip, ~finite)
        out = []
        for p_old, p_new in zip(prev, new):
            shape = (-1,) + (1,) * (p_new.dim() - 1)
            p = torch.where(clip.view(shape), p_new * scale.view(shape), p_new)
            out.append(torch.where(finite.view(shape), p, p_old))
        return tuple(out)

    def forward_single_frame(self, x: Tensor, state):
        hd = self.head
        if state is None:
            h = torch.zeros_like(x)
            dw = tuple(torch.zeros((x.shape[0],) + p.shape, device=x.device, dtype=x.dtype)
                       for p in self.w_pre())
            prev = None
        else:
            h, dw, prev = state

        if hd.inner_lr != 0.0 and prev is not None:
            create_graph = hd.training and torch.is_grad_enabled()
            x_prev, h_prev2 = prev
            with torch.enable_grad():
                dw_ = tuple(p if (create_graph and p.requires_grad)
                            else p.detach().requires_grad_(True) for p in dw)
                h_prev = self._step(x_prev, h_prev2, dw_)
                loss = hd.inner_loss(h_prev, x)
                grads = torch.autograd.grad(loss, dw_, create_graph=create_graph)
            if hd.random_direction:
                r = tuple(torch.randn_like(g) for g in grads)
                s = (_sq_norm(grads).sqrt() / _sq_norm(r).sqrt().clamp_min(1e-30)).to(r[0].dtype)
                grads = tuple(ri * s.view((-1,) + (1,) * (ri.dim() - 1)) for ri in r)
            sign = 1.0 if hd.inner_ascent else -1.0
            new = tuple(p + sign * hd.inner_lr * g for p, g in zip(dw_, grads))
            dw = self._guard(dw_, new) if hd.max_drift is not None else new

        h_new = self._step(x, h, dw)
        prev_new = (x.detach(), h.detach())     # the one-step truncation: h_{t-2} detached
        if not hd.training:
            dw = tuple(p.detach() for p in dw)
        return h_new, (h_new, dw, prev_new)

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


def graft_inplace(model: nn.Module, base: str, graft_points: dict, **kwargs) -> AdaptationHead:
    """Wrap one of RVM's ConvGRUs in InPlaceTTTGRU, in place. Returns the head (P only)."""
    if base not in graft_points:
        raise KeyError(f"unknown graft point {base!r}_inplace; choose from "
                       f"{[k + '_inplace' for k in graft_points]}")
    path, _ = graft_points[base]
    parent = model
    parts = path.split(".")
    for p in parts[:-1]:
        parent = getattr(parent, p)
    old = getattr(parent, parts[-1])
    ref = next(old.parameters())
    head = AdaptationHead(old.channels, **kwargs).to(ref.device, ref.dtype)
    head.train(old.training)
    wrapper = InPlaceTTTGRU(old, head)
    wrapper.train(old.training)
    setattr(parent, parts[-1], wrapper)
    print(f"[graft] {path}: ConvGRU({old.channels}) KEPT, weights adapt in place; {head}")
    return head


def resolve_loss_kind(blob: Optional[dict], cli: Optional[str]) -> str:
    """The inner loss a checkpoint was trained with ('mse' for checkpoints older than the
    field). A CLI value that disagrees is an error: P trained under one loss means nothing
    under the other."""
    saved = None if blob is None else blob.get("inner_loss", "mse")
    if saved and cli and cli != saved:
        raise SystemExit(f"--inner-loss {cli}, but the checkpoint was trained with {saved}")
    return cli or saved or "mse"
