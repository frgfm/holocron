# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from collections.abc import Iterable
from typing import Any

import torch
from torch import _foreach_div, _foreach_sqrt  # noqa: PLC2701

from ._utils import _Adaptive, _collect, _norm_bounds, _ratios

__all__ = ["LAMB"]


class LAMB(_Adaptive):
    r"""Implements the Lamb optimizer from ["Large batch optimization for deep learning: training BERT in 76 minutes"](https://arxiv.org/pdf/1904.00962v3.pdf).

    Algorithm 2 in version 3 uses uncorrected moments. Scale the Adam direction,
    including weight decay, by the clipped weight norm divided by the update norm.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        betas: beta coefficients used for running averages
        eps: numerical stability term
        weight_decay: weight decay (L2 penalty)
        scale_clip: bounds on the weight norm used for layer adaptation (default 0 to 10)
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        scale_clip: tuple[float, float] | None = None,
    ) -> None:
        if len(betas) != 2:
            raise ValueError("LAMB requires two beta parameters")
        self.scale_clip = _norm_bounds(scale_clip)
        super().__init__(params, lr, betas, eps, weight_decay, scale_clip=self.scale_clip)

    def _update(self, group: dict[str, Any]) -> None:
        beta1, beta2 = group["betas"]
        clip = group.get("scale_clip", self.defaults["scale_clip"])
        params, grads, avg, square, _ = _collect(self, group, "exp_avg", "exp_avg_sq")
        if not params:
            return
        torch._foreach_lerp_(avg, grads, 1 - beta1)
        torch._foreach_mul_(square, beta2)
        torch._foreach_addcmul_(square, grads, grads, value=1 - beta2)
        denom = _foreach_sqrt(square)
        torch._foreach_add_(denom, group["eps"])
        updates = _foreach_div(avg, denom)
        if group["weight_decay"]:
            torch._foreach_add_(updates, params, alpha=group["weight_decay"])
        ratios = list(_ratios(params, updates, clip))
        for p, ratio in zip(params, ratios, strict=True):
            self.state[p]["local_lr"] = ratio
        torch._foreach_mul_(updates, ratios)
        torch._foreach_add_(params, updates, alpha=-group["lr"])
