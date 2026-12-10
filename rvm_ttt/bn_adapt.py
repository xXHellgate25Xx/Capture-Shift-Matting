"""Streaming test-time BatchNorm adaptation: Paper 1's BN-statistics baseline (tasks.md
2026-10-26, item 2).

WHAT THIS IS
    Schneider et al. (NeurIPS 2020) replace a BatchNorm layer's training statistics with
    statistics of the test data. Here the test data is one video, seen frame by frame, and the
    baseline must be causal and per-video like C2. So every BatchNorm2d keeps its running
    mean and variance and, before normalising frame t, moves them towards frame t's own
    statistics (over batch and space; biased variance, as BN itself uses):

        mu  <- (1 - m) mu  + m mean_t(x)        var <- (1 - m) var + m var_t(x)

    and then normalises with the updated values, as eval-mode BN does.
        m = 0   stock exactly (the buffers never move);
        m = 1   pure per-frame statistics: Schneider's N = 0, i.e. BN in train mode at batch 1.
    `reset()` restores the trained statistics; call it at the start of every clip.

    Nothing is trained and no parameter changes; only the BN buffers move. RVM stays in
    eval(). Needs seq_chunk 1, or the statistics pool over several future frames.
"""

from __future__ import annotations

from typing import List

import torch
from torch import nn


class OnlineBN:
    """Hooks every BatchNorm2d of `model` so its statistics follow the stream."""

    def __init__(self, model: nn.Module, momentum: float) -> None:
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"momentum must be in [0, 1], got {momentum}")
        self.m = float(momentum)
        self.bns: List[nn.BatchNorm2d] = [b for b in model.modules()
                                          if isinstance(b, nn.BatchNorm2d)]
        if not self.bns:
            raise ValueError("the model has no BatchNorm2d")
        if any(b.running_mean is None for b in self.bns):
            raise ValueError("every BatchNorm2d must track running statistics")
        self.saved = [(b.running_mean.clone(), b.running_var.clone()) for b in self.bns]
        self.updates = 0
        self.handles = [b.register_forward_pre_hook(self._hook) for b in self.bns]

    def _hook(self, bn: nn.BatchNorm2d, inputs) -> None:
        x = inputs[0]
        with torch.no_grad():
            dims = [0] + list(range(2, x.ndim))
            mean, var = x.mean(dim=dims), x.var(dim=dims, unbiased=False)
            bn.running_mean.mul_(1.0 - self.m).add_(mean, alpha=self.m)
            bn.running_var.mul_(1.0 - self.m).add_(var, alpha=self.m)
        self.updates += 1

    def reset(self) -> None:
        """Back to the trained statistics: the start of a new video."""
        with torch.no_grad():
            for b, (mu, var) in zip(self.bns, self.saved):
                b.running_mean.copy_(mu)
                b.running_var.copy_(var)

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.reset()

    def __repr__(self) -> str:
        return f"OnlineBN(momentum={self.m}, layers={len(self.bns)})"
