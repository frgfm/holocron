import pytest
import torch
from torch import nn
from torch.optim import SGD

from holocron.optim import wrapper
from holocron.trainer import ClassificationTrainer


@pytest.mark.parametrize("cls", [wrapper.Lookahead, wrapper.Scout])
def test_wrapper(cls):
    p = nn.Parameter(torch.ones(2))
    optimizer = SGD([p], lr=0.1)
    opt = cls(optimizer)
    for _ in range(6):
        opt.zero_grad()
        assert p.grad is None
        p.sum().backward()
        opt.step()
    assert (p < torch.ones(2)).all()
    assert len(repr(opt).split("\n")) == len(repr(optimizer).split("\n")) + 4


def test_lookahead_scheduler_and_amp():
    p = nn.Parameter(torch.ones(1))
    opt = wrapper.Lookahead(SGD([p], lr=0.1), sync_period=2)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.1)
    scaler = torch.amp.GradScaler("cpu", init_scale=128.0)
    for grad in (1.0, float("inf"), 1.0):
        opt.zero_grad()
        scaler.scale(p.sum() * grad).backward()
        scaler.step(opt)
        scaler.update()
        if grad == 1:
            scheduler.step()
    assert opt.fast_steps == 2
    torch.testing.assert_close(p, torch.tensor([0.945]))


def test_lookahead_trainer_reset():
    model = nn.Linear(2, 1)
    base = SGD(model.parameters(), lr=0.1, momentum=0.9)
    opt = wrapper.Lookahead(base)
    trainer = ClassificationTrainer(model, None, None, nn.MSELoss(), opt, device="cpu")
    model.weight.grad = torch.ones_like(model.weight)
    opt.step()
    with trainer._preserve_training_state():
        trainer._reset_opt(0.01)
        assert trainer.optimizer.fast_steps == 0
    assert opt.fast_steps == 1
    assert base.state
    trainer._reset_opt(0.02)
    assert opt.param_groups is base.param_groups
    assert base.param_groups[0]["lr"] == 0.02
    assert not base.state
    assert opt.fast_steps == 0
    torch.testing.assert_close(opt.slow_params[0][0], model.weight)


def test_scout():
    p = nn.Parameter(torch.ones(2))
    optimizer = wrapper.Scout(SGD([p], lr=0.125), sync_rate=0.25, sync_period=3)
    for gradient in (1.0, 2.0, 3.0):
        p.grad = torch.tensor([gradient, 0.0])
        optimizer.step()
    torch.testing.assert_close(p, torch.tensor([0.625, 1.0]))


@pytest.mark.parametrize("optimizer_cls", [wrapper.Lookahead, wrapper.Scout])
@pytest.mark.parametrize("saved_steps", [2, 3])
def test_wrapper_checkpoint_resume(optimizer_cls, saved_steps, tmp_path):
    params = [nn.Parameter(torch.tensor([1.0, -2.0])), nn.Parameter(torch.tensor([3.0]))]
    base = SGD([{"params": [p], "lr": lr} for p, lr in zip(params, [0.1, 0.2], strict=True)], momentum=0.9)
    original = optimizer_cls(base, sync_rate=0.8, sync_period=3)

    def step(optimizer, parameters, index):
        for p in parameters:
            p.grad = p.detach().square() + index + 1
        optimizer.step()

    step(original, params, 0)
    params.append(nn.Parameter(torch.tensor([0.5])))
    original.add_param_group({"params": [params[-1]], "lr": 0.05})
    for index in range(1, saved_steps):
        step(original, params, index)
    path = tmp_path / "checkpoint.pth"
    torch.save({"params": params, "optimizer": original.state_dict()}, path)
    checkpoint = torch.load(path, weights_only=True)
    restored_params = [nn.Parameter(p.detach().clone()) for p in checkpoint["params"]]
    restored = optimizer_cls(SGD([{"params": [p]} for p in restored_params], lr=0.01))
    restored.load_state_dict(checkpoint["optimizer"])

    # Continue through the next synchronization and a complete subsequent cycle.
    for index in range(saved_steps, saved_steps + 4):
        step(original, params, index)
        step(restored, restored_params, index)
        torch.testing.assert_close(restored_params, params, rtol=0, atol=0)
