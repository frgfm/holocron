# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, _foreach_add, _foreach_neg, _foreach_sub  # noqa: PLC2701 - PyTorch multi-tensor operations.
from torch.optim import Adam

from ._utils import _batches, _collect, _denominators

__all__ = ["AdaBelief", "adabelief"]


class AdaBelief(Adam):
    r"""Implements the AdaBelief optimizer from ["AdaBelief Optimizer: Adapting Stepsizes by the Belief in
    Observed Gradients"](https://arxiv.org/pdf/2010.07468.pdf).

    AdaBelief estimates variance from the residual after updating the mean.
    Without weight decay, the update at step $t \ge 1$ is

    $$
    \begin{aligned}
    m_t &\leftarrow \beta_1 m_{t-1}+(1-\beta_1)g_t \\
    s_t &\leftarrow \beta_2 s_{t-1}+(1-\beta_2)(g_t-m_t)^2+\epsilon \\
    \theta_t &\leftarrow \theta_{t-1}-\eta\,
    \frac{m_t/(1-\beta_1^t)}{\sqrt{s_t/(1-\beta_2^t)}+\epsilon},
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_{t-1}$, $\theta_0$ is the initial
    parameter value and $\eta$ is the learning rate. The exponential averages
    use smoothing coefficients $(\beta_1,\beta_2)\in[0,1)^2$ and start at
    $m_0=s_0=0$. The stability term $\epsilon>0$ enters both the variance and the denominator.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        betas: coefficients used for running averages
        eps: stabilize both the running variance and the final denominator
        weight_decay: weight decay (L2 penalty)
        amsgrad: use AMSGrad
        maximize: maximize the objective by negating gradients
        decoupled_weight_decay: apply decay separately from the moments
        foreach: use multi-tensor updates (automatic on CUDA)
    """

    @staticmethod
    def _check_options(group: dict[str, Any]) -> None:
        for option in ("fused", "capturable", "differentiable"):
            if group.get(option):
                raise ValueError(f"AdaBelief does not support {option}=True")

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Reject Adam-only flags before Adam can advertise internal gradient scaling."""
        self._check_options(self.defaults)
        self._check_options(param_group)
        super().add_param_group(param_group)

    def __setstate__(self, state: dict[str, Any]) -> None:
        for group in state["param_groups"]:
            self._check_options(group)
        super().__setstate__(state)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        """Perform one optimizer update.

        Returns:
            Optional closure loss.
        """
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        for group in self.param_groups:
            maximum = "max_exp_avg_sq" if group["amsgrad"] else None
            adabelief(
                *_collect(self, group, "exp_avg", "exp_avg_sq", maximum),
                group["amsgrad"],
                *group["betas"],
                group["lr"],
                group["weight_decay"],
                group["eps"],
                maximize=group["maximize"],
                decoupled_weight_decay=group.get("decoupled_weight_decay", False),
                foreach=group["foreach"],
            )
        return loss


def adabelief(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    max_exp_avg_sqs: list[Tensor],
    state_steps: list[int],
    amsgrad: bool,
    beta1: float,
    beta2: float,
    lr: float,
    weight_decay: float,
    eps: float,
    *,
    maximize: bool = False,
    decoupled_weight_decay: bool = False,
    foreach: bool | None = None,
) -> None:
    """Perform an AdaBelief update using residuals from the updated first moment."""
    if foreach or (foreach is None and params and params[0].is_cuda):
        for step, (ps, gradients, avg, var, maximum) in _batches(
            state_steps, params, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs
        ):
            gs = _foreach_neg(gradients) if maximize else gradients
            if weight_decay:
                if decoupled_weight_decay:
                    torch._foreach_mul_(ps, 1 - lr * weight_decay)
                else:
                    gs = _foreach_add(gs, ps, alpha=weight_decay)
            torch._foreach_lerp_(avg, gs, 1 - beta1)
            residuals = _foreach_sub(gs, avg)
            torch._foreach_mul_(var, beta2)
            torch._foreach_addcmul_(var, residuals, residuals, value=1 - beta2)
            torch._foreach_add_(var, eps)
            denom = _denominators(var, maximum if amsgrad else [], 1 - beta2**step, eps)
            torch._foreach_addcdiv_(ps, avg, denom, value=-lr / (1 - beta1**step))
        return
    for i, param in enumerate(params):
        grad = -grads[i] if maximize else grads[i]
        if weight_decay:
            if decoupled_weight_decay:
                param.mul_(1 - lr * weight_decay)
            else:
                grad = grad.add(param, alpha=weight_decay)
        avg = exp_avgs[i].lerp_(grad, 1 - beta1)
        residual = grad - avg
        var = exp_avg_sqs[i].mul_(beta2).addcmul_(residual, residual, value=1 - beta2).add_(eps)
        if amsgrad:
            var = torch.maximum(max_exp_avg_sqs[i], var, out=max_exp_avg_sqs[i])
        step = state_steps[i]
        denom = var.sqrt().div_(math.sqrt(1 - beta2**step)).add_(eps)
        param.addcdiv_(avg, denom, value=-lr / (1 - beta1**step))
