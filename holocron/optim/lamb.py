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
    r"""Implements the LAMB optimizer from ["Large batch optimization for deep learning: training BERT in 76 minutes"](https://arxiv.org/pdf/1904.00962v3.pdf).

    The moment estimates are

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    m_{t+1} &\leftarrow \beta_1 m_t + (1 - \beta_1) g_t \\
    v_{t+1} &\leftarrow \beta_2 v_t + (1 - \beta_2) g_t^2
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_t$,
    $(\beta_1, \beta_2) \in [0, 1)^2$ are the exponential average smoothing coefficients,
    $m_0 = 0,\ v_0 = 0$.

    The update step uses the uncorrected moments from Algorithm 2 in version 3.

    $$
    \begin{aligned}
    r_t &\leftarrow \frac{m_{t+1}}{\sqrt{v_{t+1}} + \epsilon} + \lambda \theta_t \\
    \gamma_t &\leftarrow \frac{\phi(\lVert \theta_t \rVert)}{\lVert r_t \rVert} \\
    \theta_{t+1} &\leftarrow \theta_t - \alpha \gamma_t r_t
    \end{aligned}
    $$

    where $\theta_t$ is the parameter value at step $t$ ($\theta_0$ being the initialization value),
    $\phi$ is a clipping function,
    $\alpha$ is the learning rate, $\lambda \geq 0$ is the weight decay, $\epsilon > 0$. If either norm is zero, $\gamma_t = 1$.

    Args:
        params: iterable of parameters to optimize or dicts defining parameter groups
        lr: learning rate
        betas: beta coefficients used for running averages
        eps: term added to the denominator to improve numerical stability
        weight_decay: weight decay (L2 penalty)
        scale_clip: the lower and upper bounds for the weight norm used in LAMB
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
