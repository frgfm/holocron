# holocron.optim

## Optimizers

Reference scripts accept `--opt adan`. Use `--opt-fused` for AdamP on Metal or fused AdamW and SGD.

::: holocron.optim.LARS
    options:
        heading_level: 3
        members: no

LARS scales gradients before momentum. Restart old momentum buffers. Use `lars=False` to skip a group.

::: holocron.optim.LAMB
    options:
        heading_level: 3
        members: no

::: holocron.optim.RaLars
    options:
        heading_level: 3
        members: no

::: holocron.optim.TAdam
    options:
        heading_level: 3
        members: no

::: holocron.optim.AdaBelief
    options:
        heading_level: 3
        members: no

AdaBelief now adds `eps` to both variance and denominator. Review existing settings.
Use `foreach=True` for batching. Fused, capturable and differentiable Adam modes are unsupported.

::: holocron.optim.AdamP
    options:
        heading_level: 3
        members: no

AdamP now uses the same channel-first projection and decoupled decay for new and resumed runs.
Older checkpoints still load, but subsequent updates can differ.

```python
optimizer = holocron.optim.AdamP(model.parameters(), mps_fused=True)
```

A parameter group uses fusion only with contiguous FP32 MPS parameters, gradients, and state, zero weight decay,
and `amsgrad=False`. Each parameter, its gradient, and its moment buffers must use distinct storage.
Unsupported groups, missing `torch.mps.compile_shader`, and compilation failures use ordinary AdamP.
Execution errors propagate without retrying and can leave parameters and moments partly updated. Restore both
the model and optimizer from a checkpoint before continuing.

`mps_fused` defaults to `False` and remains a constructor preference when loading optimizer state. Mixed precision
can still use fusion when parameters and unscaled gradients are FP32. Full-training accuracy equivalence remains
unverified.

::: holocron.optim.Adan
    options:
        heading_level: 3
        members: no

Older Adan checkpoints lack the last gradient. The first difference after loading is zero.

::: holocron.optim.AdEMAMix
    options:
        heading_level: 3
        members: no

AdEMAMix uses decoupled decay. Optional warmups count active updates per parameter.

## Optimizer wrappers

Pass the base optimizer to the wrapper, for example `Lookahead(AdamW(model.parameters()))`.

::: holocron.optim.Lookahead
    options:
        heading_level: 3
        members: no

::: holocron.optim.Scout
    options:
        heading_level: 3
        members: no
