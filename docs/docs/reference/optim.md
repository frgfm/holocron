# holocron.optim

## Optimizers

Use `--opt` in classification, detection and segmentation.
Use `--opt-fused` for AdamP on Metal or fused AdamW and SGD.
Muon, MuSGD, schedule-free AdamW and Lion require real, dense gradients.
For FP16 parameters, schedule-free AdamW and Muon's AdamW fallback keep Adam moments in FP32.

::: holocron.optim.Muon
    options:
        heading_level: 3
        members: no

With `--opt muon`, the scripts use AdamW for embeddings, named prediction heads and the first
and last weights of rank two or higher. Both updates share `--lr`. In a custom loop, choose
groups and learning rates explicitly.

```python
from holocron.optim import Muon

optimizer = Muon([
    {"params": model.features.parameters()},
    {"params": model.head.parameters(), "use_muon": False, "lr": 3e-4},
])
```

AdamW uses `betas=(0.9, 0.999)` and `eps=1e-8`. Set `use_muon=True` to project depthwise
filters too. Muon batches equal shapes and normalizes each layer independently.

::: holocron.optim.MuSGD
    options:
        heading_level: 3
        members: no

`--opt musgd` mixes both updates equally, including on depthwise kernels.
SGD applies decay after the Muon step. Use `--sched cosine` for constant momentum.

::: holocron.optim.AdamWScheduleFree
    options:
        heading_level: 3
        members: no

With `--opt schedulefree`, the trainer skips the scheduler and uses averaged weights for
validation and checkpoints. `--warmup-steps` counts optimizer updates. Before validation,
the trainer refreshes unfrozen BatchNorm statistics on up to 50 extra batches without gradients.
Skip this pass with `--bn-update-steps 0` or `fit_n_epochs(..., bn_update_steps=0)`.

In a custom loop, switch modes together.

```python
from holocron.optim import AdamWScheduleFree

optimizer = AdamWScheduleFree(model.parameters(), warmup_steps=100)
model.train()
optimizer.train()
optimizer.zero_grad()
loss = criterion(model(inputs), targets)
loss.backward()
optimizer.step()

optimizer.eval()
# Refresh BatchNorm statistics here if needed.
model.eval()
```

When gradients are missing, bias correction counts each parameter's active updates.
Warmup and averaging follow the group. Save both state dictionaries in evaluation mode to
resume averaging. The scripts restore weights and counters with `--resume` and restart averaging.

::: holocron.optim.Lion
    options:
        heading_level: 3
        members: no

Use `--opt lion --lr 1e-4` to start with Lion's default learning rate.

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

Use `--opt adan` in the reference scripts. Older checkpoints lack the last gradient.
The first difference after loading is zero.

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
