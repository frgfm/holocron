# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

import math
from collections.abc import Callable, Iterable, Iterator
from itertools import groupby
from typing import Any

import torch
from torch import Tensor, _foreach_norm, _foreach_sqrt  # noqa: PLC2701 - PyTorch multi-tensor operations.
from torch.optim import Optimizer


def _active(group: dict[str, Any]) -> tuple[list[Tensor], list[Tensor]]:
    # Select dense parameters and gradients without advancing skipped parameters.
    params = [p for p in group["params"] if p.grad is not None]
    grads = [p.grad for p in params]
    if any(g.layout != torch.strided for g in grads):
        raise RuntimeError("Sparse gradients are not supported")
    return params, grads


def _collect(optimizer: Optimizer, group: dict[str, Any], *keys: str | None) -> tuple[list[Any], ...]:
    # Collect aligned buffer lists. Adam may restore integer steps as tensors.
    params, grads = _active(group)
    states = [optimizer.state[p] for p in params]
    for p, grad, state in zip(params, grads, states, strict=True):
        if not state:
            state.update({key: torch.zeros_like(p) for key in keys if key})
        elif state.get("prev_grad", False) is None:
            # First active step after loading a pre-fix Adan checkpoint.
            state["prev_grad"] = grad.clone()
        state["step"] = int(state.get("step", 0)) + 1
    buffers = ([s[key] for s in states] if key else [] for key in keys)
    return params, grads, *buffers, [s["step"] for s in states]


def _batches(steps: list[int], *tensors: list[Tensor]) -> Iterator[tuple[int, tuple[list[Tensor], ...]]]:
    # Share bias corrections only among parameters at the same step.
    if not steps:
        return
    if steps.count(steps[0]) == len(steps):
        yield steps[0], tensors
        return
    step_at = steps.__getitem__
    for step, indices in groupby(sorted(range(len(steps)), key=step_at), step_at):
        ids = list(indices)
        yield step, tuple([values[i] for i in ids] if values else [] for values in tensors)


def _denominators(squares: list[Tensor], maxima: list[Tensor], correction: float, eps: float) -> tuple[Tensor, ...]:
    # Apply AMSGrad and normalize second moments without overwriting them.
    if maxima:
        torch._foreach_maximum_(maxima, squares)
    denom = _foreach_sqrt(maxima or squares)
    torch._foreach_div_(denom, math.sqrt(correction))
    torch._foreach_add_(denom, eps)
    return denom


def _norm_bounds(clip: tuple[float, float] | None) -> tuple[float, float]:
    # Validate bounds for layer-wise adaptation.
    if clip is None:
        return 0.0, 10.0
    if len(clip) != 2 or not 0 <= clip[0] <= clip[1]:
        raise ValueError(f"Invalid scale_clip: {clip}")
    return clip


def _ratios(
    params: list[Tensor], updates: list[Tensor], clip: tuple[float, float], decay: float = 0, coefficient: float = 1
) -> Iterator[Tensor]:
    # Reduce the norms together so that the zero checks and scaling stay on device.
    pairs = zip(_foreach_norm(params), _foreach_norm(updates), strict=True)
    for _, group in groupby(pairs, lambda pair: (pair[0].device, pair[0].dtype)):
        weights, norms = map(torch.stack, zip(*group, strict=True))
        if decay:
            norms.add_(weights, alpha=decay)
        scale = weights.clamp(*clip)
        if coefficient != 1:
            scale.mul_(coefficient)
        yield from torch.where((weights == 0) | (norms == 0), 1.0, scale / norms).unbind()


class _Adaptive(Optimizer):
    """Common parameter validation and dense updates for moment-based optimizers."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        betas: tuple[float, ...],
        eps: float,
        weight_decay: float,
        **options: Any,
    ) -> None:
        if not lr >= 0 or not eps >= 0 or not weight_decay >= 0:
            raise ValueError("lr, eps and weight_decay must be non-negative")
        if not all(0 <= beta < 1 for beta in betas):
            raise ValueError("Betas must be in [0, 1)")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, **options))

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Performs a single optimization step.

        Arguments:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            loss value
        """
        with torch.enable_grad():
            loss = closure() if closure is not None else None
        for group in self.param_groups:
            self._update(group)
        return loss

    def _update(self, group: dict[str, Any]) -> None:
        raise NotImplementedError
