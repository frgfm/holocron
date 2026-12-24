# Copyright (C) 2022-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor

from ._utils import _Adaptive, _batches, _collect, _denominators

__all__ = ["Adan", "adan"]


class Adan(_Adaptive):
    r"""Implements the Adan optimizer from ["Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep
    Models"](https://arxiv.org/pdf/2208.06677.pdf).

    On the $t$-th active update, Adan uses the gradient difference $d_t$ to
    compute the Nesterov direction $u_t$. The update is

    $$
    \begin{aligned}
    d_t &\leftarrow g_t-g_{t-1} \\
    m_t &\leftarrow \beta_1 m_{t-1}+(1-\beta_1)g_t \\
    v_t &\leftarrow \beta_2 v_{t-1}+(1-\beta_2)d_t \\
    n_t &\leftarrow \beta_3 n_{t-1}+(1-\beta_3)(g_t+\beta_2 d_t)^2 \\
    u_t &\leftarrow \frac{m_t/(1-\beta_1^t)+\beta_2 v_t/(1-\beta_2^t)}
    {\sqrt{n_t/(1-\beta_3^t)}+\epsilon} \\
    \theta_t &\leftarrow \frac{\theta_{t-1}-\eta u_t}{1+\eta\lambda},
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_{t-1}$ and $g_0=g_1$ makes
    the first difference zero. The exponential averages start at $m_0=v_0=n_0=0$
    with smoothing coefficients $(\beta_1,\beta_2,\beta_3)\in[0,1)^3$.
    Here $\theta_0$ is the initial parameter value, $\eta$ is the learning rate,
    $\lambda\ge 0$ is weight decay and $\epsilon>0$ stabilizes the denominator.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        betas: coefficients used for running averages
        eps: numerical stability term
        weight_decay: decoupled weight decay applied through the final division
        amsgrad: use AMSGrad
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float, float] = (0.98, 0.92, 0.99),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
    ) -> None:
        if len(betas) != 3:
            raise ValueError("Adan requires three beta parameters")
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad=amsgrad, adan_version=2)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("amsgrad", False)
            if "adan_version" not in group:
                # Earlier versions never stored the last gradient. Restart the difference at zero.
                for p in group["params"]:
                    if p in self.state:
                        self.state[p]["prev_grad"] = None
                group["adan_version"] = 2

    def _update(self, group: dict[str, Any]) -> None:
        maximum = "max_exp_avg_delta" if group["amsgrad"] else None
        adan(
            *_collect(self, group, "prev_grad", "exp_avg", "exp_avg_sq", "exp_avg_delta", maximum),
            group["amsgrad"],
            *group["betas"],
            group["lr"],
            group["weight_decay"],
            group["eps"],
        )


def adan(
    params: list[Tensor],
    grads: list[Tensor],
    prev_grads: list[Tensor],
    exp_avgs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    exp_avg_deltas: list[Tensor],
    max_exp_avg_deltas: list[Tensor],
    state_steps: list[int],
    amsgrad: bool,
    beta1: float,
    beta2: float,
    beta3: float,
    lr: float,
    weight_decay: float,
    eps: float,
) -> None:
    """Perform an Adan update. The first active gradient has zero difference."""
    # Keep the original checkpoint keys: exp_avg_sq holds differences and exp_avg_delta holds squares.
    for step, (ps, gs, prev, avg, diff, square, maximum) in _batches(
        state_steps, params, grads, prev_grads, exp_avgs, exp_avg_sqs, exp_avg_deltas, max_exp_avg_deltas
    ):
        torch._foreach_lerp_(avg, gs, 1 - beta1)
        adjusted = gs
        if step > 1:
            # Reuse the history buffer for the negative difference, then the adjusted gradient.
            torch._foreach_sub_(prev, gs)
            torch._foreach_mul_(diff, beta2)
            torch._foreach_add_(diff, prev, alpha=beta2 - 1)
            torch._foreach_mul_(prev, -beta2)
            torch._foreach_add_(prev, gs)
            adjusted = prev
        torch._foreach_mul_(square, beta3)
        torch._foreach_addcmul_(square, adjusted, adjusted, value=1 - beta3)
        torch._foreach_copy_(prev, gs)
        denom = _denominators(square, maximum if amsgrad else [], 1 - beta3**step, eps)
        torch._foreach_addcdiv_(ps, avg, denom, value=-lr / (1 - beta1**step))
        torch._foreach_addcdiv_(ps, diff, denom, value=-lr * beta2 / (1 - beta2**step))
        if weight_decay:
            torch._foreach_div_(ps, 1 + weight_decay * lr)
