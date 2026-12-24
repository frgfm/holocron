# Copyright (C) 2024-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor, _foreach_div  # noqa: PLC2701 - PyTorch multi-tensor operations.

from ._utils import _Adaptive, _batches, _collect, _denominators

__all__ = ["AdEMAMix", "ademamix"]


class AdEMAMix(_Adaptive):
    r"""Implements the AdEMAMix optimizer from ["The AdEMAMix Optimizer: Better, Faster, Older"](https://arxiv.org/pdf/2409.03137).

    AdEMAMix combines fast and slow gradient averages $m_t$ and $s_t$.
    Only $m_t$ and the second moment $v_t$ receive bias correction.

    $$
    \begin{aligned}
    m_t &\leftarrow \beta_1 m_{t-1}+(1-\beta_1)g_t \\
    s_t &\leftarrow \beta_{3,t}s_{t-1}+(1-\beta_{3,t})g_t \\
    v_t &\leftarrow \beta_2 v_{t-1}+(1-\beta_2)g_t^2 \\
    u_t &\leftarrow \frac{m_t/(1-\beta_1^t)+\alpha_t s_t}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon} \\
    \theta_t &\leftarrow (1-\eta\lambda)\theta_{t-1}-\eta u_t .
    \end{aligned}
    $$

    Here $g_t$ is the loss gradient at $\theta_{t-1}$, $\theta_0$ is the initial
    parameter value and $m_0=s_0=v_0=0$. The exponential smoothing coefficients
    satisfy $(\beta_1,\beta_2,\beta_{3,t})\in[0,1)^3$. The learning rate is $\eta$,
    weight decay is $\lambda\ge 0$ and $\epsilon>0$ stabilizes the denominator.
    Without warmup, the slow average has weight $\alpha_t=\alpha\ge 0$ and
    smoothing coefficient $\beta_{3,t}=\beta_3$.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        betas: coefficients used for running averages
        alpha: mixing weight for the slow gradient average
        eps: numerical stability term
        weight_decay: decoupled weight decay
        alpha_warmup: number of updates to increase alpha linearly from zero
        beta3_warmup: number of updates to increase the slow half-life from that of beta1
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float, float] = (0.9, 0.999, 0.9999),
        alpha: float = 5.0,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        alpha_warmup: int | None = None,
        beta3_warmup: int | None = None,
    ) -> None:
        if len(betas) != 3:
            raise ValueError("AdEMAMix requires three beta parameters")
        if not alpha >= 0:
            raise ValueError("alpha must be non-negative")
        for warmup in (alpha_warmup, beta3_warmup):
            if warmup is not None and (not isinstance(warmup, int) or warmup < 1):
                raise ValueError("warmup lengths must be positive integers")
        super().__init__(
            params, lr, betas, eps, weight_decay, alpha=alpha, alpha_warmup=alpha_warmup, beta3_warmup=beta3_warmup
        )

    def _update(self, group: dict[str, Any]) -> None:
        ademamix(
            *_collect(self, group, "exp_avg", "exp_avg_slow", "exp_avg_sq"),
            *group["betas"],
            group["alpha"],
            group["lr"],
            group["weight_decay"],
            group["eps"],
            alpha_warmup=group.get("alpha_warmup"),
            beta3_warmup=group.get("beta3_warmup"),
        )


def _half_life(beta: float) -> float:
    return math.log(0.5) / math.log(beta) if beta else 0.0


def ademamix(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    exp_avgs_slow: list[Tensor],
    exp_avg_sqs: list[Tensor],
    state_steps: list[int],
    beta1: float,
    beta2: float,
    beta3: float,
    alpha: float,
    lr: float,
    weight_decay: float,
    eps: float,
    *,
    alpha_warmup: int | None = None,
    beta3_warmup: int | None = None,
) -> None:
    """Perform an AdEMAMix update, warming up each parameter on its active steps."""
    for step, (ps, gs, fast, slow, square) in _batches(
        state_steps, params, grads, exp_avgs, exp_avgs_slow, exp_avg_sqs
    ):
        mix = alpha * min(1.0, step / alpha_warmup) if alpha_warmup else alpha
        beta = beta3
        if beta3_warmup and step < beta3_warmup:
            t = step / beta3_warmup
            half_life = (1 - t) * _half_life(beta1) + t * _half_life(beta3)
            beta = 0.5 ** (1 / half_life) if half_life else 0.0

        torch._foreach_lerp_(fast, gs, 1 - beta1)
        torch._foreach_lerp_(slow, gs, 1 - beta)
        torch._foreach_mul_(square, beta2)
        torch._foreach_addcmul_(square, gs, gs, value=1 - beta2)
        denom = _denominators(square, [], 1 - beta2**step, eps)
        if weight_decay:
            torch._foreach_mul_(ps, 1 - lr * weight_decay)
        update = _foreach_div(fast, 1 - beta1**step)
        torch._foreach_add_(update, slow, alpha=mix)
        torch._foreach_addcdiv_(ps, update, denom, value=-lr)
