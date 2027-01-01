# Copyright (C) 2026-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from typing import Any

import torch
from torch import _foreach_lerp  # noqa: PLC2701
from torch.optim.optimizer import ParamsT

from ._utils import _Optimizer, _params

__all__ = ["Lion"]


class Lion(_Optimizer):
    r"""Implements Lion from ["Symbolic Discovery of Optimization Algorithms"](https://arxiv.org/abs/2302.06675).

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    u_t &\leftarrow \operatorname{sign}(\beta_1 m_t + (1-\beta_1)g_t) \\
    m_{t+1} &\leftarrow \beta_2 m_t + (1-\beta_2)g_t
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_t$, $(\beta_1,\beta_2) \in [0,1)^2$
    are the smoothing coefficients and $m_0 = 0$.

    $$
    \theta_{t+1} \leftarrow (1-\alpha\lambda)\theta_t - \alpha u_t
    $$

    where $\theta_t$ is the parameter value at step $t$ ($\theta_0$ being the initial value),
    $\alpha$ is the learning rate and $\lambda \geq 0$ is the weight decay.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        betas: smoothing coefficients for the update and momentum
        weight_decay: decoupled weight decay
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0,
    ) -> None:
        if len(betas) != 2:
            raise ValueError("Lion requires two betas")
        super().__init__(params, lr=lr, betas=betas, weight_decay=weight_decay)

    def _update(self, group: dict[str, Any]) -> None:
        params = _params(group)
        if not params:
            return
        grads = [p.grad for p in params]
        beta1, beta2 = group["betas"]
        lr = group["lr"]
        avg = self._buffers(params, "exp_avg")
        updates = _foreach_lerp(avg, grads, 1 - beta1)
        torch._foreach_sign_(updates)
        if group["weight_decay"]:
            torch._foreach_mul_(params, 1 - lr * group["weight_decay"])
        torch._foreach_add_(params, updates, alpha=-lr)
        torch._foreach_lerp_(avg, grads, 1 - beta2)
