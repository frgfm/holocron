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

    The moment estimates are

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    m_{t+1} &\leftarrow \beta_1 m_t + (1 - \beta_1) g_t \\
    v_{t+1} &\leftarrow \beta_2 v_t + (1 - \beta_2) (g_t - g_{t-1}) \\
    n_{t+1} &\leftarrow \beta_3 n_t + (1 - \beta_3) [g_t + \beta_2 (g_t - g_{t-1})]^2
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_t$,
    $(\beta_1, \beta_2, \beta_3) \in [0, 1)^3$ are the exponential average smoothing coefficients,
    $m_0 = v_0 = n_0 = 0$ and $g_{-1} = g_0$.

    Then we correct their biases using

    $$
    \begin{aligned}
    \hat{m_{t+1}} &\leftarrow \frac{m_{t+1}}{1 - \beta_1^{t+1}} \\
    \hat{v_{t+1}} &\leftarrow \frac{v_{t+1}}{1 - \beta_2^{t+1}} \\
    \hat{n_{t+1}} &\leftarrow \frac{n_{t+1}}{1 - \beta_3^{t+1}}
    \end{aligned}
    $$

    Finally, the update step is

    $$
    \begin{aligned}
    p_t &\leftarrow \frac{\hat{m_{t+1}} + \beta_2 \hat{v_{t+1}}}{\sqrt{\hat{n_{t+1}}} + \epsilon} \\
    \theta_{t+1} &\leftarrow \frac{\theta_t - \alpha p_t}{1 + \lambda \alpha}
    \end{aligned}
    $$

    where $\theta_t$ is the parameter value at step $t$ ($\theta_0$ being the initialization value),
    $\alpha$ is the learning rate, $\lambda \geq 0$ is the weight decay, $\epsilon > 0$.

    Args:
        params: iterable of parameters to optimize or dicts defining parameter groups
        lr: learning rate
        betas: coefficients used for running averages
        eps: term added to the denominator to improve numerical stability
        weight_decay: decoupled weight decay
        amsgrad: whether to use the AMSGrad variant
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
    r"""Functional API that performs Adan algorithm computation.
    See [`Adan`][holocron.optim.Adan] for details.
    """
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
