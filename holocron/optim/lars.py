# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from collections.abc import Callable, Iterable

import torch
from torch import _foreach_add, _foreach_mul  # noqa: PLC2701
from torch.optim import SGD
from torch.optim.sgd import sgd

from ._utils import _active, _norm_bounds, _ratios

__all__ = ["LARS"]


class LARS(SGD):
    r"""Implements the LARS optimizer from ["Large batch training of convolutional networks"](https://arxiv.org/pdf/1708.03888.pdf).

    The local learning rate multiplier is

    $$
    \forall t \geq 0,\quad
    \gamma_t \leftarrow \frac{c\,\phi(\lVert \theta_t \rVert)}
    {\lVert g_t \rVert + \lambda \lVert \theta_t \rVert}
    $$

    where $\theta_t$ is the parameter value at step $t$ ($\theta_0$ being the initialization value),
    $g_t$ is the loss gradient at $\theta_t$, $c$ is the trust coefficient,
    $\phi$ clips the weight norm to the bounds in `scale_clip` and $\lambda \geq 0$ is the weight decay.
    If the weight norm or denominator is zero, or the group sets `lars=False`, $\gamma_t = 1$.

    With zero dampening and no Nesterov acceleration, we estimate the momentum using

    $$
    v_{t+1} \leftarrow m v_t + \gamma_t (g_t + \lambda \theta_t)
    $$

    where $m$ is the momentum and $v_0 = 0$.

    Finally, the update step is

    $$
    \theta_{t+1} \leftarrow \theta_t - \alpha_t v_{t+1}
    $$

    where $\alpha_t$ is the learning rate at step $t$.

    Args:
        params: iterable of parameters to optimize or dicts defining parameter groups
        lr: learning rate
        momentum: momentum factor
        weight_decay: weight decay (L2 penalty)
        dampening: dampening for momentum
        nesterov: enables Nesterov momentum
        scale_clip: the lower and upper bounds for the weight norm in the numerator
        trust_coeff: multiplier on the norm ratio
    """

    def __init__(
        self,
        params: Iterable[torch.nn.parameter.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        scale_clip: tuple[float, float] | None = None,
        *,
        trust_coeff: float = 1.0,
    ) -> None:
        if not trust_coeff >= 0:
            raise ValueError(f"Invalid trust coefficient: {trust_coeff}")
        super().__init__(params, lr, momentum, dampening, weight_decay, nesterov)
        self.scale_clip = _norm_bounds(scale_clip)
        options = {"scale_clip": self.scale_clip, "trust_coeff": trust_coeff, "lars": True}
        self.defaults.update(options)
        for group in self.param_groups:
            group.update(options | group)

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        """Performs a single optimization step.

        Arguments:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            loss value
        """
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        for group in self.param_groups:
            params, grads = _active(group)
            if not params:
                continue
            decay, momentum = group["weight_decay"], group["momentum"]
            # PyTorch's batched Nesterov step can modify its input directions.
            directions = _foreach_add(grads, params, alpha=decay) if decay or group["nesterov"] else grads
            if group.get("lars", True):
                ratios = _ratios(
                    params,
                    grads,
                    group.get("scale_clip", self.defaults["scale_clip"]),
                    decay,
                    group.get("trust_coeff", 1.0),
                )
                if directions is grads:
                    directions = _foreach_mul(grads, list(ratios))
                else:
                    torch._foreach_mul_(directions, list(ratios))
            buffers = [self.state[p].get("momentum_buffer") for p in params] if momentum else []
            initialize = None in buffers
            sgd(
                params,
                list(directions),
                buffers,
                lr=group["lr"],
                momentum=momentum,
                dampening=group["dampening"],
                nesterov=group["nesterov"],
                weight_decay=0,
                maximize=False,
            )
            if initialize:
                for p, buf in zip(params, buffers, strict=True):
                    self.state[p]["momentum_buffer"] = buf
        return loss
