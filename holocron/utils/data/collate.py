# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.


from functools import lru_cache

import torch
from torch import Tensor
from torch.distributions.beta import Beta
from torch.utils.data import default_collate

__all__ = ["Mixup"]


_beta = lru_cache(maxsize=1)(Beta)


class Mixup(torch.nn.Module):
    """Implements a batch collate function with MixUp strategy from
    ["mixup: Beyond Empirical Risk Minimization"](https://arxiv.org/pdf/1710.09412.pdf).

    Mixing updates floating-point inputs and already encoded targets in place.
    The permutation uses the input device's random generator.

    Example:
        ```python
        import torch
        from holocron.utils.data import Mixup
        mix = Mixup(num_classes=10, alpha=0.4)
        loader = torch.utils.data.DataLoader(dataset, batch_size, collate_fn=mix.collate)
        ```

    Args:
        num_classes: number of expected classes
        alpha: mixup factor
    """

    def __init__(self, num_classes: int, alpha: float = 0.2) -> None:
        super().__init__()
        self.num_classes: int = num_classes
        if alpha < 0:
            raise ValueError("`alpha` must be non-negative")
        self.alpha = alpha

    def forward(self, inputs: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:  # noqa: D102
        if targets.ndim == 1 and self.num_classes > 1:
            targets = inputs.new_zeros((len(inputs), self.num_classes)).scatter_(
                1, targets[:, None].to(inputs.device), 1
            )
        else:
            targets = targets.to(inputs)
            if targets.ndim == 1:
                targets = targets[:, None]
        if self.alpha:
            lam = _beta(self.alpha, self.alpha).sample()
            index = torch.randperm(len(inputs), device=inputs.device)
            other = inputs.index_select(0, index).mul_(1 - lam)
            inputs.mul_(lam).add_(other)
            other = targets.index_select(0, index).mul_(1 - lam)
            targets.mul_(lam).add_(other)
        return inputs, targets

    def collate(self, batch: list[tuple[Tensor, int]]) -> tuple[Tensor, Tensor]:
        """Collate and mix a batch using a worker-picklable bound method.

        Args:
            batch: dataset images and class indices

        Returns:
            Collated mixed images and soft class targets.
        """
        return self(*default_collate(batch))
