# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections.abc import Callable, Iterable
from functools import lru_cache
from importlib.resources import files
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.optim import Adam

from ._utils import _collect

__all__ = ["AdamP", "adamp"]


class AdamP(Adam):
    r"""Implements the AdamP optimizer from ["AdamP: Slowing Down the Slowdown for Momentum Optimizers on
    Scale-invariant Weights"](https://arxiv.org/pdf/2006.08217.pdf).

    At step $t \ge 1$, compute the Adam direction

    $$
    \begin{aligned}
    m_t &\leftarrow \beta_1 m_{t-1}+(1-\beta_1)g_t \\
    v_t &\leftarrow \beta_2 v_{t-1}+(1-\beta_2)g_t^2 \\
    u_t &\leftarrow \frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\epsilon},
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at the current weights,
    $(\beta_1,\beta_2)\in[0,1)^2$ are the exponential smoothing coefficients,
    $m_0=v_0=0$ and $\epsilon>0$ stabilizes the denominators.

    View the weights as rows $w_i$ of length $d$, first by output channel,
    then as one layer. Use the first view satisfying
    $\max_i |\cos(w_i,g_{t,i})| < \delta/\sqrt d$. For each row in that view,

    $$
    \begin{aligned}
    a_i &\leftarrow w_i/(\lVert w_i\rVert_2+\epsilon) \\
    q_i &\leftarrow u_{t,i}-\langle a_i,u_{t,i}\rangle a_i \\
    w_i' &\leftarrow (1-\eta\lambda r)w_i-\eta q_i .
    \end{aligned}
    $$

    Here $\delta$ sets the cosine similarity threshold and $q_i$ is the projection
    of $u_{t,i}$ onto the tangent plane at $w_i$. In the update for $w_i'$,
    $\eta$ is the learning rate, $\lambda\ge 0$ is weight decay and $r$ is
    `wd_ratio`. If neither view matches, or for scalars and vectors, use
    $q_i=u_{t,i}$ and $r=1$.

    Args:
        params: parameters or parameter groups
        lr: learning rate
        betas: coefficients for the first and second moments
        eps: numerical stability term
        weight_decay: decoupled weight decay
        amsgrad: whether to use the AMSGrad variant
        delta: threshold for projection
        mps_fused: opt into Metal fusion for contiguous FP32 MPS tensors without decay or AMSGrad
        wd_ratio: weight decay multiplier for projected tensors
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        delta: float = 0.1,
        mps_fused: bool = False,
        *,
        wd_ratio: float = 0.1,
    ) -> None:
        if not 0 <= wd_ratio <= 1 or not delta >= 0:
            raise ValueError("AdamP requires 0 <= wd_ratio <= 1 and delta >= 0")
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad)
        self.delta = delta
        self.mps_fused = mps_fused
        self.defaults.update(delta=delta, wd_ratio=wd_ratio)
        for group in self.param_groups:
            group.setdefault("delta", delta)
            group.setdefault("wd_ratio", wd_ratio)

    def __getstate__(self) -> dict[str, Any]:
        return dict(super().__getstate__(), delta=self.delta, mps_fused=self.mps_fused)

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        for group in self.param_groups:
            group.setdefault("delta", self.delta)
            group.setdefault("wd_ratio", self.defaults["wd_ratio"])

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
            adamp(
                *_collect(self, group, "exp_avg", "exp_avg_sq", maximum),
                group["amsgrad"],
                *group["betas"],
                group["lr"],
                group["weight_decay"],
                group["eps"],
                group["delta"],
                mps_fused=self.mps_fused,
                wd_ratio=group["wd_ratio"],
            )
        return loss


def _projection(
    param: Tensor, grad: Tensor, update: Tensor, rows: int, delta: float, eps: float
) -> tuple[Tensor, Tensor]:
    weights = param.reshape(rows, -1)
    cosine = F.cosine_similarity(weights, grad.reshape_as(weights), eps=eps).abs()
    project = cosine.amax() < delta / math.sqrt(weights.size(1))
    unit = weights / torch.linalg.vector_norm(weights, dim=1, keepdim=True).add_(eps)
    radial = (unit * update.reshape_as(unit)).sum(dim=1, keepdim=True) * unit
    return project, radial.reshape_as(param)


def adamp(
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
    delta: float,
    *,
    mps_fused: bool = False,
    wd_ratio: float = 0.1,
) -> None:
    """Perform an AdamP update without reading device-side projection decisions on the host."""
    if mps_fused and _mps_adamp(
        params, grads, exp_avgs, exp_avg_sqs, state_steps, amsgrad, beta1, beta2, lr, weight_decay, eps, delta
    ):
        return
    for i, param in enumerate(params):
        grad = grads[i]
        step = state_steps[i]
        avg = exp_avgs[i].mul_(beta1).add_(grad, alpha=1 - beta1)
        square = exp_avg_sqs[i].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        if amsgrad:
            square = torch.maximum(max_exp_avg_sqs[i], square, out=max_exp_avg_sqs[i])
        denom = square.sqrt().div_(math.sqrt(1 - beta2**step)).add_(eps)
        correction = 1 - beta1**step
        if param.ndim < 2 or delta == 0:
            if weight_decay:
                param.mul_(1 - lr * weight_decay)
            param.addcdiv_(avg, denom, value=-lr / correction)
            continue
        if not param.numel():
            continue
        update = avg.div(correction).div_(denom)
        project, radial = _projection(param, grad, update, 1, delta, eps)
        if param.size(0) > 1:
            channel, by_channel = _projection(param, grad, update, param.size(0), delta, eps)
            radial = torch.where(channel, by_channel, radial)
            project = channel | project
        if weight_decay:
            # Keep the factor in the parameter dtype even if the global default is different.
            decay = lr * weight_decay
            param.mul_(project.to(param.dtype).mul_(decay * (1 - wd_ratio)).add_(1 - decay))
        param.add_(torch.where(project, update - radial, update), alpha=-lr)


@lru_cache(maxsize=1)
def _mps_adamp_shader() -> Any | None:
    compiler = getattr(torch.mps, "compile_shader", None)
    if compiler is None:
        return None
    try:
        shader = compiler(files("holocron.optim").joinpath("adamp.metal").read_text(encoding="utf-8"))
        if any(
            getattr(kernel, "max_threads_per_threadgroup", 0) < 256 for kernel in (shader.moments, shader.statistics)
        ):
            return None
    except Exception:  # noqa: BLE001 - Optional shader compilers can raise version-specific exceptions.
        # Compilation has not touched optimizer state; cache the ordinary fallback.
        return None
    return shader


def _mps_adamp(
    params: list[Tensor],
    grads: list[Tensor],
    avgs: list[Tensor],
    squares: list[Tensor],
    steps: list[int],
    amsgrad: bool,
    beta1: float,
    beta2: float,
    lr: float,
    weight_decay: float,
    eps: float,
    delta: float,
) -> bool:
    if torch.is_grad_enabled() or amsgrad or not params:
        return False
    if any(isinstance(value, Tensor) for value in (beta1, beta2, lr, weight_decay, eps, delta)):
        return False
    if weight_decay != 0 or any(
        tensor.device.type != "mps"
        or tensor.dtype != torch.float32
        or not tensor.is_contiguous()
        or tensor.is_neg()
        or not 0 < tensor.numel() < 2**32
        for tensors in zip(params, grads, avgs, squares, strict=True)
        for tensor in tensors
    ):
        return False
    if any(
        tensor.shape != tensors[0].shape
        for tensors in zip(params, grads, avgs, squares, strict=True)
        for tensor in tensors[1:]
    ) or any(
        len({tensor.untyped_storage().data_ptr() for tensor in tensors}) != 4
        for tensors in zip(params, grads, avgs, squares, strict=True)
    ):
        return False
    shader = _mps_adamp_shader()
    if shader is None:
        return False
    # Metal bindings distinguish integer and float constants, including vector elements.
    beta1, beta2, lr, eps, delta = (float(value) for value in (beta1, beta2, lr, eps, delta))
    for param, grad, avg, square, step in zip(params, grads, avgs, squares, steps, strict=True):
        n = param.numel()
        groups = (n + 255) // 256
        update = torch.empty_like(param)
        partials = torch.empty((groups, 2), device=param.device, dtype=param.dtype)
        shader.moments(
            update,
            param,
            grad,
            avg,
            square,
            partials,
            [beta1, beta2, 1 - beta1, 1 - beta2],
            [1 - beta1**step, math.sqrt(1 - beta2**step)],
            eps,
            n,
            threads=groups * 256,
            group_size=256,
        )
        torch.autograd.graph.increment_version((avg, square))
        if param.ndim < 2 or delta == 0:
            param.add_(update, alpha=-lr)
            continue
        rows = param.size(0)
        width = n // rows
        factor = torch.empty((rows + 1, 3), device=param.device, dtype=param.dtype)
        rejected = torch.zeros(1, device=param.device, dtype=torch.int32)
        shader.statistics(
            factor,
            param,
            grad,
            update,
            partials,
            groups,
            n,
            eps,
            delta,
            width,
            rejected,
            threads=(rows + 1) * 256,
            group_size=256,
        )
        shader.apply_update(param, update, factor, lr, n, width, rejected, threads=n)
        torch.autograd.graph.increment_version(param)
    return True
