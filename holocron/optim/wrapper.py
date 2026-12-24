# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

from collections.abc import Callable
from typing import Any

import torch
from torch.optim.optimizer import Optimizer

__all__ = ["Lookahead", "Scout"]


class Lookahead(Optimizer):
    r"""Implements the Lookahead optimizer wrapper from ["Lookahead Optimizer: k steps forward, 1 step back"](https://arxiv.org/pdf/1907.08610.pdf).

    Example:
        ```python
        from torch.optim import AdamW
        from holocron.optim.wrapper import Lookahead
        model = ...
        opt = AdamW(model.parameters(), lr=3e-4)
        opt_wrapper = Lookahead(opt)
        ```

    Args:
        base_optimizer: base parameter optimizer
        sync_rate: rate of weight synchronization
        sync_period: number of updates between synchronizations
    """

    def __init__(
        self,
        base_optimizer: torch.optim.Optimizer,
        sync_rate: float = 0.5,
        sync_period: int = 6,
    ) -> None:
        if not 0 <= sync_rate <= 1:
            raise ValueError(f"Expected sync_rate between 0 and 1, received {sync_rate}")
        if not isinstance(sync_period, int) or sync_period < 1:
            raise ValueError(f"expected positive integer as sync_period, received: {sync_period}")
        super().__init__(base_optimizer.param_groups, {"sync_rate": sync_rate, "sync_period": sync_period})
        self.base_optimizer = base_optimizer
        self.reset()

    def reset(self) -> None:
        """Restart averaging after the trainer rebuilds the base parameter groups."""
        self.defaults = dict(self.defaults, **self.base_optimizer.defaults)
        self.param_groups = self.base_optimizer.param_groups
        self.slow_params = [[p.detach().clone() for p in g["params"]] for g in self.param_groups]
        self.fast_steps = 0

    def __getstate__(self) -> dict[str, Any]:
        return dict(
            super().__getstate__(),
            base_optimizer=self.base_optimizer,
            slow_params=self.slow_params,
            fast_steps=self.fast_steps,
        )

    def state_dict(self) -> dict[str, Any]:  # noqa: D102
        return dict(
            **super().state_dict(),
            base_state_dict=self.base_optimizer.state_dict(),
            defaults=self.defaults.copy(),
            fast_steps=self.fast_steps,
            slow_params=self.slow_params,
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # noqa: D102
        self.base_optimizer.load_state_dict(state_dict["base_state_dict"])
        super().load_state_dict(state_dict)
        # Older checkpoints expose separate slow groups. Schedulers and AMP must see fast weights.
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(state_dict["defaults"])
        self.fast_steps = state_dict["fast_steps"]
        for group, saved_params in zip(self.slow_params, state_dict["slow_params"], strict=True):
            for p, saved in zip(group, saved_params, strict=True):
                p.copy_(saved)

    def zero_grad(self, set_to_none: bool = True) -> None:  # noqa: D102
        self.base_optimizer.zero_grad(set_to_none)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        """Performs a single optimization step.

        Arguments:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            loss value
        """
        loss = self.base_optimizer.step(closure)
        self.fast_steps += 1
        if self.fast_steps % self.defaults["sync_period"] == 0:
            self.sync_params(self.defaults["sync_rate"])
        return loss

    def __repr__(self) -> str:
        base = repr(self.base_optimizer).replace("\n", "\n\t")
        return (
            f"{type(self).__name__} (\nbase_optimizer={base},"
            f"\nsync_rate={self.defaults['sync_rate']},\nsync_period={self.defaults['sync_period']},\n)"
        )

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Adds a parameter group to base optimizer (fast weights) and its corresponding slow version

        Args:
            param_group: parameter group
        """
        # Optimizer.__init__ passes groups already registered with the base optimizer.
        if hasattr(self, "base_optimizer"):
            self.base_optimizer.add_param_group(param_group)
            self.slow_params.append([p.detach().clone() for p in self.param_groups[-1]["params"]])

    @torch.no_grad()
    def sync_params(self, sync_rate: float = 0.0) -> None:
        """Synchronize parameters as follows:
        slow_param <- slow_param + sync_rate * (fast_param - slow_param)

        Args:
            sync_rate: synchronization rate of parameters
        """
        for group, slow in zip(self.param_groups, self.slow_params, strict=True):
            if slow:
                if sync_rate > 0:
                    torch._foreach_lerp_(slow, group["params"], sync_rate)
                torch._foreach_copy_(group["params"], slow)


class Scout(Lookahead):
    """Implements a new optimizer wrapper based on ["Lookahead Optimizer: k steps forward, 1 step back"](https://arxiv.org/pdf/1907.08610.pdf).

    Example:
        ```python
        from torch.optim import AdamW
        from holocron.optim.wrapper import Scout
        model = ...
        opt = AdamW(model.parameters(), lr=3e-4)
        opt_wrapper = Scout(opt)
        ```

    Args:
        base_optimizer: base parameter optimizer
        sync_rate: rate of weight synchronization
        sync_period: number of step performed on fast weights before weight synchronization
    """

    def reset(self) -> None:  # noqa: D102
        super().reset()
        self.buffer = [p.unsqueeze(0) for group in self.slow_params for p in group]

    def add_param_group(self, param_group: dict[str, Any]) -> None:  # noqa: D102
        super().add_param_group(param_group)
        if hasattr(self, "base_optimizer"):
            self.buffer.extend(p.unsqueeze(0) for p in self.slow_params[-1])

    def state_dict(self) -> dict[str, Any]:  # noqa: D102
        return dict(**super().state_dict(), buffer=self.buffer)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:  # noqa: D102
        super().load_state_dict(state_dict)
        params = [p for group in self.param_groups for p in group["params"]]
        self.buffer = [saved.to(p).clone() for p, saved in zip(params, state_dict["buffer"], strict=True)]

    def step(self, closure: Callable[[], float] | None = None) -> float | None:  # type: ignore[override]
        """Performs a single optimization step.

        Arguments:
            closure: A closure that reevaluates the model and returns the loss.

        Returns:
            loss value
        """
        # Update fast params
        loss = self.base_optimizer.step(closure)
        self.fast_steps += 1
        # Add it to buffer
        idx = 0
        for group in self.base_optimizer.param_groups:
            for p in group["params"]:
                self.buffer[idx] = torch.cat((self.buffer[idx], p.data.clone().detach().unsqueeze(0)))
                idx += 1
        # Synchronization every sync_period steps on fast params
        if self.fast_steps % self.defaults["sync_period"] == 0:
            # Compute STD of updates
            update_similarity = []
            for _ in range(len(self.buffer)):
                p = self.buffer.pop()
                update = p[1:] - p[:-1]
                max_dev = (update - torch.mean(update, dim=0)).abs().max(dim=0).values
                update_similarity.append(torch.where(max_dev == 0, 0, torch.std(update, dim=0) / max_dev).mean().item())
            update_coherence = sum(update_similarity) / len(update_similarity)

            sync_rate = max(1 - update_coherence, self.defaults["sync_rate"])
            # sync_rate = self.defaults['sync_rate']
            self.sync_params(sync_rate)
            # Reset buffer
            self.buffer = [p.unsqueeze(0) for group in self.slow_params for p in group]

        return loss
