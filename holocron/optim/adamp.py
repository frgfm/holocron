# Copyright (C) 2019-2027, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections.abc import Callable, Iterable
from functools import lru_cache
from importlib.resources import files
from typing import Any

import torch
from torch import Tensor
from torch.optim import Adam

from ._utils import _batches, _collect, _denominators

__all__ = ["AdamP", "adamp"]


class AdamP(Adam):
    r"""Implements the AdamP optimizer from ["AdamP: Slowing Down the Slowdown for Momentum Optimizers on
    Scale-invariant Weights"](https://arxiv.org/pdf/2006.08217.pdf).

    The moment estimates are

    $$
    \forall t \geq 0,\quad
    \begin{aligned}
    m_{t+1} &\leftarrow \beta_1 m_t + (1 - \beta_1) g_t \\
    v_{t+1} &\leftarrow \beta_2 v_t + (1 - \beta_2) g_t^2
    \end{aligned}
    $$

    where $g_t$ is the loss gradient at $\theta_t$,
    $(\beta_1, \beta_2) \in [0, 1)^2$ are the exponential average smoothing coefficients,
    $m_0 = 0,\ v_0 = 0$.

    Then we correct their biases using

    $$
    \begin{aligned}
    \hat{m_{t+1}} &\leftarrow \frac{m_{t+1}}{1 - \beta_1^{t+1}} \\
    \hat{v_{t+1}} &\leftarrow \frac{v_{t+1}}{1 - \beta_2^{t+1}}
    \end{aligned}
    $$

    Finally, the update step is

    $$
    \begin{aligned}
    p_t &\leftarrow \frac{\hat{m_{t+1}}}{\sqrt{\hat{v_{t+1}}} + \epsilon} \\
    (q_t, r_t) &\leftarrow \begin{cases}
      (\Pi_{\theta_t}(p_t), \rho) & \text{if projected} \\
      (p_t, 1) & \text{otherwise}
    \end{cases} \\
    \theta_{t+1} &\leftarrow (1 - \alpha \lambda r_t)\theta_t - \alpha q_t
    \end{aligned}
    $$

    where $\theta_t$ is the parameter value at step $t$ ($\theta_0$ being the initialization value),
    $\alpha$ is the learning rate, $\lambda \geq 0$ is the weight decay,
    $\rho$ is the weight decay multiplier and $\epsilon > 0$.

    For tensors with at least two dimensions, test the output channels first, then the whole layer.
    Use the first view whose rows $w_i$ of length $d$ satisfy
    $\max_i |\cos(w_i, g_{t,i})| < \delta / \sqrt{d}$, where $\delta \geq 0$ is the projection threshold.
    For each row, $\Pi_{w_i}(p_{t,i}) = p_{t,i} - \langle a_i, p_{t,i}\rangle a_i$
    with $a_i = w_i / (\lVert w_i\rVert + \epsilon)$. Otherwise skip projection.

    Args:
        params: iterable of parameters to optimize or dicts defining parameter groups
        lr: learning rate
        betas: coefficients used for running averages
        eps: term added to the denominator to improve numerical stability
        weight_decay: decoupled weight decay
        amsgrad: whether to use the AMSGrad variant
        delta: delta threshold for projection
        mps_fused: opt into Metal fusion for contiguous FP32 MPS tensors without weight decay or AMSGrad;
            other configurations use the ordinary implementation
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
        """Performs a single optimization step.

        Arguments:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            loss value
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
    grad = grad.reshape_as(weights)
    # Reuse the weight norm. Cosine clamps at eps, the projection adds eps.
    norm = torch.linalg.vector_norm(weights, dim=1, keepdim=True)
    scaled = grad / torch.linalg.vector_norm(grad, dim=1, keepdim=True).clamp_min_(eps)
    cosine = scaled.mul_(weights / norm.clamp_min(eps)).sum(1)
    project = cosine.abs_().amax() < delta / math.sqrt(weights.size(1))
    unit = weights / norm.add_(eps)
    radial = (unit * update.reshape_as(unit)).sum(dim=1, keepdim=True)
    return project, unit.mul_(radial).reshape_as(param)


def _project_update(param: Tensor, grad: Tensor, update: Tensor, delta: float, eps: float) -> tuple[Tensor, Tensor]:
    project, radial = _projection(param, grad, update, 1, delta, eps)
    if param.size(0) > 1:
        channel, by_channel = _projection(param, grad, update, param.size(0), delta, eps)
        radial = torch.where(channel, by_channel, radial)
        project = channel | project
    return project, torch.where(project, update - radial, update)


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
    r"""Functional API that performs AdamP algorithm computation.
    See [`AdamP`][holocron.optim.AdamP] for details.
    """
    if mps_fused and _mps_adamp(
        params, grads, exp_avgs, exp_avg_sqs, state_steps, amsgrad, beta1, beta2, lr, weight_decay, eps, delta
    ):
        return
    batch = bool(params) and all(p.is_cuda for p in params)
    if batch:
        torch._foreach_mul_(exp_avgs, beta1)
        torch._foreach_add_(exp_avgs, grads, alpha=1 - beta1)
        torch._foreach_mul_(exp_avg_sqs, beta2)
        torch._foreach_addcmul_(exp_avg_sqs, grads, grads, value=1 - beta2)
        # Batch vectors without retaining a model-sized list of denominators.
        ids = [i for i, p in enumerate(params) if p.ndim < 2]
        for step, (ps, avgs, squares, maxima) in _batches(
            [state_steps[i] for i in ids],
            [params[i] for i in ids],
            [exp_avgs[i] for i in ids],
            [exp_avg_sqs[i] for i in ids],
            [max_exp_avg_sqs[i] for i in ids] if amsgrad else [],
        ):
            if weight_decay:
                torch._foreach_mul_(ps, 1 - lr * weight_decay)
            denoms = _denominators(squares, maxima, 1 - beta2**step, eps)
            torch._foreach_addcdiv_(ps, avgs, denoms, value=-lr / (1 - beta1**step))
    for i, param in enumerate(params):
        if batch and param.ndim < 2:
            continue
        grad, avg, square = grads[i], exp_avgs[i], exp_avg_sqs[i]
        if not batch:
            avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            square.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        step = state_steps[i]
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
        project, update = _project_update(param, grad, avg.div(correction).div_(denom), delta, eps)
        if weight_decay:
            # Keep the factor in the parameter dtype even if the global default is different.
            decay = lr * weight_decay
            param.mul_(project.to(param.dtype).mul_(decay * (1 - wd_ratio)).add_(1 - decay))
        param.add_(update, alpha=-lr)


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
