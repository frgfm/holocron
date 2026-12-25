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
from torch.optim.optimizer import ParamsT


def _params(group: dict[str, Any], *, real_only: bool = True) -> list[Tensor]:
    params = [p for p in group["params"] if p.grad is not None]
    if any(p.grad.layout != torch.strided or (real_only and p.dtype.is_complex) for p in params):
        raise RuntimeError("Sparse gradients or unsupported complex parameters")
    return params


def _active(group: dict[str, Any], *, real_only: bool = False) -> tuple[list[Tensor], list[Tensor]]:
    params = _params(group, real_only=real_only)
    return params, [p.grad for p in params]


def _collect(
    optimizer: Optimizer, group: dict[str, Any], *keys: str | None, real_only: bool = False
) -> tuple[list[Any], ...]:
    # Collect aligned buffer lists. Adam may restore integer steps as tensors.
    params, grads = _active(group, real_only=real_only)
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


class _Optimizer(Optimizer):
    _fp32_moments: tuple[str, ...] = ()

    def __init__(self, params: ParamsT, **defaults: Any) -> None:
        super().__init__(params, defaults)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Validate both defaults and per-group overrides."""
        self._validate(self.defaults | param_group)
        super().add_param_group(param_group)

    def _validate(self, group: dict[str, Any]) -> None:
        if not all(group.get(key, 0) >= 0 for key in ("lr", "eps", "weight_decay")):
            raise ValueError("lr, eps and weight_decay must be non-negative")
        if "betas" in self.defaults:
            betas = group["betas"]
            if len(betas) != len(self.defaults["betas"]) or not all(0 <= beta < 1 for beta in betas):
                raise ValueError(f"Expected {len(self.defaults['betas'])} betas in [0, 1)")

    def _buffers(
        self, params: list[Tensor], key: str, init: Callable[[Tensor], Tensor] = torch.zeros_like
    ) -> list[Tensor]:
        return [state[key] if key in (state := self.state[p]) else state.setdefault(key, init(p)) for p in params]

    def _adam_inputs(self, params: list[Tensor], grads: list[Tensor]) -> tuple[list[Tensor], ...]:
        # Both squared gradients and Adam's default epsilon can underflow in FP16.
        def zeros(p: Tensor) -> Tensor:
            return torch.zeros_like(p, dtype=torch.float32 if p.dtype == torch.float16 else p.dtype)

        grads = [g.float() if g.dtype == torch.float16 else g for g in grads]
        return grads, *(self._buffers(params, key, zeros) for key in self._fp32_moments)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Retain full precision for Adam moments when PyTorch casts state to FP16."""
        super().load_state_dict(state_dict)
        if not self._fp32_moments:
            return
        for group, saved in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for p, idx in zip(group["params"], saved["params"], strict=True):
                if p.dtype == torch.float16 and idx in state_dict["state"]:
                    state = state_dict["state"][idx]
                    self.state[p].update({
                        k: state[k].to(p.device, torch.float32) for k in self._fp32_moments if k in state
                    })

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


class _Adaptive(_Optimizer):
    """Common parameter defaults for moment-based optimizers."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        betas: tuple[float, ...],
        eps: float,
        weight_decay: float,
        **options: Any,
    ) -> None:
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, **options)
