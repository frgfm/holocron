# Copyright (C) 2026-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from typing import Any, Self

import torch
from torch import _foreach_div  # noqa: PLC2701
from torch.optim.optimizer import ParamsT

from ._utils import _batches, _collect, _denominators, _Optimizer

__all__ = ["AdamWScheduleFree"]


class AdamWScheduleFree(_Optimizer):
    r"""Implements schedule-free AdamW from ["The Road Less Scheduled"](https://arxiv.org/abs/2405.15682).

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    \theta_t &\leftarrow \beta_1 x_t + (1-\beta_1)z_t \\
    v_{t+1} &\leftarrow \beta_2 v_t + (1-\beta_2)g_t^2 \\
    z_{t+1} &\leftarrow z_t-\alpha_t\left(\frac{g_t}{\sqrt{v_{t+1}/(1-\beta_2^{t+1})}+\epsilon}+\lambda\theta_t\right)
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at the training weights $\theta_t$, $x_0=z_0=\theta_0$,
    $v_0=0$, $\beta_1 \in (0,1)$, $\beta_2 \in [0,1)$, $\epsilon > 0$,
    $\lambda \geq 0$ is the weight decay and $\alpha_t$ is the learning rate after optional linear warmup scaling.

    The evaluation and training weights are

    $$
    \begin{aligned}
    x_{t+1} &\leftarrow (1-c_t)x_t+c_t z_{t+1} \\
    \theta_{t+1} &\leftarrow \beta_1 x_{t+1}+(1-\beta_1)z_{t+1}
    \end{aligned}
    $$

    where $c_t=w_t/\sum_{i=0}^t w_i$, $w_t=(\max_{0\leq i\leq t}\alpha_i)^2$
    and $c_t=0$ if all weights are zero.

    Args:
        params: parameters or parameter groups
        lr: learning rate after warmup
        betas: interpolation and second moment coefficients
        eps: denominator constant
        weight_decay: weight decay at the training weights
        warmup_steps: number of updates to reach the learning rate
    """

    _fp32_moments = ("exp_avg_sq",)

    def __init__(
        self,
        params: ParamsT,
        lr: float = 0.0025,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0,
        warmup_steps: int = 0,
    ) -> None:
        if len(betas) != 2:
            raise ValueError("AdamWScheduleFree requires two betas")
        super().__init__(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            warmup_steps=warmup_steps,
            step=0,
            weight_sum=0.0,
            lr_max=0.0,
            train_mode=False,
        )

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Start new groups in the current optimizer mode."""
        if self.param_groups:
            param_group["train_mode"] = self.param_groups[0]["train_mode"]
        super().add_param_group(param_group)

    def _validate(self, group: dict[str, Any]) -> None:
        super()._validate(group)
        if not group["betas"][0] or not group["eps"]:
            raise ValueError("beta1 and eps must be positive")
        if not isinstance(group["warmup_steps"], int) or group["warmup_steps"] < 0:
            raise ValueError("warmup_steps must be a non-negative integer")

    @torch.no_grad()
    def train(self, mode: bool = True) -> Self:
        """Switch between training and averaged weights.

        Returns:
            This optimizer.
        """
        for group in self.param_groups:
            if group["train_mode"] != mode:
                params = [p for p in group["params"] if "z" in self.state.get(p, {})]
                if params:
                    beta = group["betas"][0]
                    torch._foreach_lerp_(params, [self.state[p]["z"] for p in params], 1 - (beta if mode else 1 / beta))
                group["train_mode"] = mode
        return self

    def eval(self) -> Self:
        """Select averaged weights for evaluation and checkpointing.

        Returns:
            This optimizer.
        """
        return self.train(False)

    def _update(self, group: dict[str, Any]) -> None:
        if not group["train_mode"]:
            raise RuntimeError("Call optimizer.train() before stepping AdamWScheduleFree")
        params, grads, steps = _collect(self, group, real_only=True)
        if not params:
            return
        beta1, beta2 = group["betas"]
        step = group["step"] = group["step"] + 1
        lr = group["lr"] * (step / max(step, group["warmup_steps"]))
        peak = group["lr_max"] = max(lr, group["lr_max"])
        weight = peak * peak
        group["weight_sum"] += weight
        c = weight / group["weight_sum"] if weight else 0
        z = self._buffers(params, "z", torch.clone)
        grads, squares = self._adam_inputs(params, grads)
        torch._foreach_mul_(squares, beta2)
        torch._foreach_addcmul_(squares, grads, grads, value=1 - beta2)
        # Warmup and averaging follow the group. Bias correction counts only active gradients.
        for count, (weights, g, v, fast) in _batches(steps, params, grads, squares, z):
            updates = _foreach_div(g, _denominators(v, [], 1 - beta2**count, group["eps"]))
            if group["weight_decay"]:
                torch._foreach_add_(updates, weights, alpha=group["weight_decay"])
            torch._foreach_lerp_(weights, fast, c)
            torch._foreach_add_(weights, updates, alpha=-lr * (1 - beta1 * (1 - c)))
            torch._foreach_add_(fast, updates, alpha=-lr)
