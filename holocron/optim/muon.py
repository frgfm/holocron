# Copyright (C) 2026-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from itertools import groupby
from operator import attrgetter
from typing import Any

import torch
from torch import Tensor, _foreach_add, _foreach_lerp  # noqa: PLC2701
from torch.optim.adamw import adamw
from torch.optim.optimizer import ParamsT

from ._utils import _Optimizer, _params

__all__ = ["MuSGD", "Muon"]


def _orthogonalize(updates: tuple[Tensor, ...], steps: int) -> Tensor:
    # Each filter is a row. Form the smaller Gram matrix, independently per layer.
    x = (torch.stack(updates) if len(updates) > 1 else updates[0].unsqueeze(0)).flatten(2)
    if x.is_cuda and x.dtype != torch.float64 and torch.cuda.is_bf16_supported(including_emulation=False):
        x = x.bfloat16()
    elif x.dtype in {torch.float16, torch.bfloat16}:
        x = x.float()
    tall = x.size(1) > x.size(2)
    if tall:
        x = x.mT
    x = x.div(x.norm(dim=(1, 2), keepdim=True).clamp_min_(1e-7))
    for _ in range(steps):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, poly, x, beta=3.4445)
    return (x.mT if tall else x).to(updates[0].dtype)


class _Muon(_Optimizer):
    def _validate(self, group: dict[str, Any]) -> None:
        super()._validate(group)
        if not 0 <= group["momentum"] < 1:
            raise ValueError("momentum must be in [0, 1)")
        if not isinstance(group["ns_steps"], int) or group["ns_steps"] < 1:
            raise ValueError("ns_steps must be a positive integer")

    @staticmethod
    def _split(group: dict[str, Any]) -> tuple[list[Tensor], list[Tensor]]:
        params = _params(group)
        enabled = group["use_muon"]
        if enabled is False:
            return [], params
        matrices = [p for p in params if p.ndim >= 2 and p.numel() and (enabled or p.ndim == 2 or p.size(1) > 1)]
        if len(matrices) == len(params):
            return matrices, []
        selected = set(matrices)
        return matrices, [p for p in params if p not in selected]

    def _muon(self, params: list[Tensor], group: dict[str, Any], lr: float, *, hybrid: bool = False) -> None:
        beta = group["momentum"]
        params.sort(key=attrgetter("shape"))
        grads = [p.grad for p in params]
        buffers = self._buffers(params, "momentum_buffer")
        torch._foreach_lerp_(buffers, grads, 1 - beta)
        updates = _foreach_lerp(grads, buffers, beta) if group["nesterov"] else buffers
        batches = groupby(
            zip(params, updates, strict=True), lambda pair: (pair[0].shape, pair[0].device, pair[0].dtype)
        )
        for (shape, _, _), batch in batches:
            weights, directions = zip(*batch, strict=True)
            projected = _orthogonalize(directions, group["ns_steps"])
            rows, cols = shape[-2:] if hybrid else projected.shape[1:]
            scale = math.sqrt(max(1, rows / cols))
            torch._foreach_add_(weights, projected.view(-1, *shape).unbind(), alpha=-lr * scale)


class Muon(_Muon):
    r"""Implements [Muon](https://kellerjordan.github.io/posts/muon/) for matrices and convolution kernels.

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    m_{t+1} &\leftarrow \mu m_t + (1-\mu)g_t \\
    u_t &\leftarrow \mu m_{t+1} + (1-\mu)g_t
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_t$, $\mu \in [0,1)$ is the momentum
    and $m_0=0$. Without Nesterov acceleration, $u_t=m_{t+1}$.

    For a weight of shape $(r,d_1,\ldots,d_n)$, reshape $u_t$ into $r$ rows and
    $c=\prod_i d_i$ columns. For $X_0=u_t/\max(\lVert u_t\rVert_F,10^{-7})$,
    the Newton-Schulz iteration is

    $$
    \begin{aligned}
    A_j &\leftarrow X_j X_j^\top \\
    X_{j+1} &\leftarrow 3.4445 X_j + (2.0315 A_j^2-4.775 A_j)X_j
    \end{aligned}
    $$

    After $k$ iterations, $\operatorname{NS}(u_t)=X_k$. The update in this view is

    $$
    \theta_{t+1} \leftarrow (1-\alpha\lambda)\theta_t
    -\alpha\sqrt{\max(1,r/c)}\,\operatorname{NS}(u_t)
    $$

    where $\theta_t$ is the parameter value at step $t$ ($\theta_0$ being the initial value),
    $\alpha$ is the learning rate and $\lambda \geq 0$ is the weight decay.

    Args:
        params: parameters or parameter groups
        lr: learning rate for both Muon and AdamW
        momentum: momentum coefficient
        weight_decay: decoupled weight decay
        nesterov: enable Nesterov acceleration
        ns_steps: Newton-Schulz iterations per update
        use_muon: by default use AdamW for scalars, vectors and single-input-channel filters.
            Set False for AdamW only or True for Muon on all tensors of rank two or higher.
    """

    _fp32_moments = ("exp_avg", "exp_avg_sq")

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0,
        nesterov: bool = True,
        ns_steps: int = 5,
        use_muon: bool | None = None,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            use_muon=use_muon,
        )

    def _update(self, group: dict[str, Any]) -> None:
        matrices, params = self._split(group)
        lr = group["lr"]
        if matrices:
            if group["weight_decay"]:
                torch._foreach_mul_(matrices, 1 - lr * group["weight_decay"])
            self._muon(matrices, group, lr)
        if not params:
            return
        adamw(
            params,
            *self._adam_inputs(params, [p.grad for p in params]),
            [],
            self._buffers(params, "step", lambda _: torch.zeros((), device="cpu")),
            foreach=True,
            lr=lr,
            weight_decay=group["weight_decay"],
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            amsgrad=False,
            maximize=False,
        )


class MuSGD(_Muon):
    r"""Combines [Muon and SGD](https://docs.ultralytics.com/reference/optim/muon/) on matrices and filters.

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    q_t &\leftarrow \theta_t - \alpha a \sqrt{\max(1,h/w)}\,\operatorname{NS}(u_t) \\
    d_t &\leftarrow g_t+\lambda q_t \\
    v_{t+1} &\leftarrow \mu v_t + d_t \\
    \theta_{t+1} &\leftarrow q_t-\alpha b(d_t+\mu v_{t+1})
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_t$, $\theta_t$ is the parameter value at step $t$
    ($\theta_0$ being the initial value),
    $u_t$ and $\operatorname{NS}$ are defined in [Muon][holocron.optim.Muon],
    $h,w$ are the last two dimensions before flattening, $\alpha$ is the learning rate,
    $a,b$ are the Muon and SGD weights, $\lambda \geq 0$ is the weight decay,
    $\mu \in [0,1)$ is the momentum and $v_0=0$.

    Without Nesterov acceleration the SGD direction is $v_{t+1}$. Scalars, vectors and
    groups with use_muon=False use SGD alone ($a=0$, $b=1$).

    Args:
        params: parameters or parameter groups
        lr: learning rate
        momentum: momentum coefficient for both updates
        weight_decay: L2 penalty in the SGD update
        nesterov: enable Nesterov acceleration
        ns_steps: Newton-Schulz iterations per update
        use_muon: enable hybrid updates for tensors of rank two or higher
        muon: weight of the orthogonalized update
        sgd: weight of the SGD update
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-3,
        momentum: float = 0.9,
        weight_decay: float = 0,
        nesterov: bool = True,
        ns_steps: int = 5,
        use_muon: bool = True,
        muon: float = 0.5,
        sgd: float = 0.5,
    ) -> None:
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            ns_steps=ns_steps,
            use_muon=use_muon,
            muon=muon,
            sgd=sgd,
        )

    def _validate(self, group: dict[str, Any]) -> None:
        super()._validate(group)
        if not group["muon"] >= 0 or not group["sgd"] >= 0:
            raise ValueError("muon and sgd must be non-negative")

    def _update(self, group: dict[str, Any]) -> None:
        matrices, others = self._split(group)
        lr = group["lr"]
        if matrices and group["muon"]:
            self._muon(matrices, group, lr * group["muon"], hybrid=True)
        if matrices and group["sgd"]:
            self._sgd(matrices, group, lr * group["sgd"])
        if others:
            self._sgd(others, group, lr)

    def _sgd(self, params: list[Tensor], group: dict[str, Any], lr: float) -> None:
        beta = group["momentum"]
        grads = [p.grad for p in params]
        if group["weight_decay"]:
            grads = _foreach_add(grads, params, alpha=group["weight_decay"])
        if beta:
            buffers = self._buffers(params, "sgd_buffer")
            torch._foreach_mul_(buffers, beta)
            torch._foreach_add_(buffers, grads)
            grads = _foreach_add(grads, buffers, alpha=beta) if group["nesterov"] else buffers
        torch._foreach_add_(params, grads, alpha=-lr)
