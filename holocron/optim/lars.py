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

    LARS scales the gradient before accumulating momentum. With zero dampening
    and no Nesterov acceleration, the update at step $t\ge 1$ is

    $$
    \begin{aligned}
    r_t &\leftarrow \frac{c\,\operatorname{clip}(\lVert\theta_{t-1}\rVert_2)}
    {\lVert g_t\rVert_2+\lambda\lVert\theta_{t-1}\rVert_2} \\
    v_t &\leftarrow \mu v_{t-1}+r_t(g_t+\lambda\theta_{t-1}) \\
    \theta_t &\leftarrow \theta_{t-1}-\eta_t v_t .
    \end{aligned}
    $$

    Here $g_t$ is the loss gradient at $\theta_{t-1}$, $\theta_0$ is the initial
    parameter value and $v_0=0$. The trust coefficient $c$ scales the weight
    norm after clipping. Here $\mu$ is momentum, $\lambda\ge 0$ is weight decay
    and $\eta_t$ is the current learning rate. Use $r_t=1$ if the weight norm
    or denominator is zero, or if the group sets `lars=False`.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        momentum: momentum factor
        weight_decay: weight decay (L2 penalty)
        dampening: dampening for momentum
        nesterov: enables Nesterov momentum
        scale_clip: bounds on the numerator weight norm (default 0 to 10)
        trust_coeff: multiplier on the norm ratio. The historical effective value is 1.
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
        """Perform one optimizer update.

        Returns:
            Optional closure loss.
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
