from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch
from torch import nn, tensor
from torch.testing import assert_close

from holocron import optim
from holocron.optim import adamp


@pytest.mark.parametrize("cls", [optim.RaLars, optim.TAdam, optim.AdamP])
def test_optimizer_step(cls):
    p = nn.Parameter(tensor([0.0, 1.0]))
    p.sum().backward()
    cls([p], weight_decay=2e-5).step()
    assert torch.isfinite(p).all()
    assert p[0] != 0


def test_lars():
    p = nn.Parameter(tensor([2.0]))
    opt = optim.LARS([p], lr=0.1, momentum=0.9, weight_decay=0.1, scale_clip=(0, 1))
    for grad in (1.0, 2.0):
        p.grad = tensor([grad])
        opt.step()
        assert p.grad.item() == grad
    assert_close(p, tensor([1.71]))
    assert p._version == 2


def test_lamb():
    p = nn.Parameter(tensor([1.0, 2.0]))
    p.grad = tensor([0.25, -0.5])
    opt = optim.LAMB([p], lr=0.1, weight_decay=0.1)
    opt.step()
    assert_close(p, tensor([0.8344578, 2.150319]))
    assert p._version == 1


@pytest.mark.parametrize("cls", [optim.LARS, optim.LAMB])
def test_zero_norm_fallback(cls):
    p, q = (nn.Parameter(x) for x in (torch.zeros(2), torch.ones(2)))
    p.grad, q.grad = torch.ones_like(p), torch.zeros_like(q)
    cls([p, q]).step()
    assert torch.isfinite(p).all()
    assert (p < 0).all()
    assert_close(q, torch.ones_like(q))


@pytest.mark.parametrize("foreach", [False, True])
def test_adabelief(foreach):
    p = nn.Parameter(tensor([1.0]))
    opt = optim.AdaBelief(
        [p],
        lr=0.1,
        betas=(0.5, 0.5),
        eps=0.125,
        foreach=foreach,
        maximize=True,
        decoupled_weight_decay=True,
        weight_decay=0.1,
        amsgrad=True,
    )
    p.grad = torch.ones_like(p)
    opt.step()
    assert_close(opt.state[p]["max_exp_avg_sq"], tensor([0.25]))
    assert_close(p, tensor([0.99 + 0.1 / (0.5**0.5 + 0.125)]))


def test_adabelief_rejects_unsupported_adam_flags():
    p = nn.Parameter(tensor([1.0]))
    for flag in ("fused", "capturable", "differentiable"):
        with pytest.raises(ValueError, match=flag):
            optim.AdaBelief([p], **{flag: True})
    with pytest.raises(ValueError, match="fused"):
        optim.AdaBelief([{"params": [p], "fused": True}])
    opt = optim.AdaBelief([p])
    state = opt.state_dict()
    state["param_groups"][0]["fused"] = True
    with pytest.raises(ValueError, match="fused"):
        opt.load_state_dict(state)


@pytest.mark.parametrize(
    ("values", "grad", "expected"),
    [
        ([1.0, 1.0], [-1.0, -1.0], [1.09, 1.09]),
        ([[1.0, 1.0]], [[-1.0, -1.0]], [[1.09, 1.09]]),
        ([[1.0, 2.0], [2.0, 1.0]], [[2.0, -1.0], [1.0, -2.0]], [[0.879, 2.058], [1.938, 1.119]]),
        ([[1.0, 2.0], [2.0, 1.0]], [[2.0, 0.0], [-1.0, 0.0]], [[0.889, 1.978], [2.078, 0.989]]),
    ],
)
def test_adamp_projection_and_decay(values, grad, expected):
    p = nn.Parameter(tensor(values, dtype=torch.float64))
    p.grad = p.new_tensor(grad)
    optim.AdamP([p], lr=0.1, weight_decay=0.1).step()
    assert_close(p, p.new_tensor(expected), rtol=1e-8, atol=1e-9)


def test_adamp_old_checkpoint(monkeypatch):
    monkeypatch.setattr(adamp, "_mps_adamp_shader", lambda: pytest.fail("CPU must not compile Metal"))
    p = nn.Parameter(torch.ones(2))
    opt = optim.AdamP([p], lr=0.1, mps_fused=True)
    checkpoint = opt.state_dict()
    del checkpoint["param_groups"][0]["delta"], checkpoint["param_groups"][0]["wd_ratio"]
    opt.load_state_dict(checkpoint)
    p.grad = -torch.ones_like(p)
    opt.step()
    assert_close(p, torch.full_like(p, 1.1))


def test_adamp_shader_unavailable_is_cached(monkeypatch):
    adamp._mps_adamp_shader.cache_clear()
    try:
        for error in (RuntimeError, SyntaxError, OSError, TypeError, ValueError, Exception):
            compiler = Mock(side_effect=error("Metal compiler unavailable"))
            monkeypatch.setattr(torch.mps, "compile_shader", compiler, raising=False)
            assert adamp._mps_adamp_shader() is None
            assert adamp._mps_adamp_shader() is None
            compiler.assert_called_once()
            adamp._mps_adamp_shader.cache_clear()
    finally:
        adamp._mps_adamp_shader.cache_clear()


requires_metal = pytest.mark.skipif(
    not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"),
    reason="Metal shaders unavailable",
)


@requires_metal
@pytest.mark.parametrize(("betas", "lr"), [((0.0, 0.0), 1.0), ((0.9, 0.999), 1e-3)])
def test_adamp_mps_fused_parity_and_versions(monkeypatch, betas, lr):
    native_adamp = adamp._mps_adamp

    def require_fusion(*args):
        assert native_adamp(*args)
        return True

    monkeypatch.setattr(adamp, "_mps_adamp", require_fusion)
    cases = [
        ([1.0, 1.0], [-1.0, -1.0]),
        ([range(257)], [[1.0, -1.0] * 128 + [1.0]]),
        ([[0.2, 0.1]], [[0.5093396902084351, -0.8605654835700989]]),
        ([[3e38, 3e38]], [[1e-5, 1e-5]]),
        ([[1.0, 2.0], [2.0, 1.0]], [[2.0, -1.0], [1.0, -2.0]]),
        ([[1.0, 2.0], [2.0, 1.0]], [[2.0, 0.0], [-1.0, 0.0]]),
        ([[1.0, 1.0]], [[-1.0, -1.0]]),
    ]
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        for values, gradients in cases:
            params = [nn.Parameter(tensor(values, device="mps", dtype=torch.float32)) for _ in range(2)]
            reference, candidate = [
                optim.AdamP([param], lr=lr, betas=betas, mps_fused=fused)
                for param, fused in zip(params, (False, True), strict=True)
            ]
            for param in params:
                param.grad = tensor(gradients, device="mps", dtype=torch.float32)
            reference.step()
            candidate.step()
            assert_close(*params, rtol=1e-5, atol=1e-6)
            assert params[1]._version > 0
            for key in ("exp_avg", "exp_avg_sq"):
                assert_close(reference.state[params[0]][key], candidate.state[params[1]][key])
                assert candidate.state[params[1]][key]._version > 0
            candidate.load_state_dict(deepcopy(candidate.state_dict()))
            reference.step()
            candidate.step()
            assert_close(*params, rtol=1e-5, atol=1e-6)
    finally:
        torch.set_default_dtype(default_dtype)


@requires_metal
def test_adamp_mps_fallback_and_amp_skip(monkeypatch):
    p = nn.Parameter(torch.ones(2, device="mps"))
    optimizer = optim.AdamP([p], mps_fused=True)
    scaler = torch.amp.GradScaler("mps", init_scale=128.0)
    scaler.scale(p.square().sum() * float("inf")).backward()
    scaler.step(optimizer)
    scaler.update()
    assert not optimizer.state
    assert_close(p, torch.ones_like(p))
    optimizer.zero_grad()
    scaler.scale(p.square().sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    assert optimizer.state[p]["step"] == 1
    assert torch.isfinite(p).all()
    optimizer.state[p]["exp_avg"] = p.grad
    with monkeypatch.context() as patch:
        patch.setattr(adamp, "_mps_adamp_shader", lambda: pytest.fail("Aliased state must fall back"))
        optimizer.step()
    optimizer.state[p]["exp_avg"] = p.grad.clone()
    shader = adamp._mps_adamp_shader()
    guarded = torch.ones(8, device="mps")
    shader.apply_update(
        guarded[:7],
        torch.ones(7, device="mps"),
        tensor([0.0, 0.0, 1.0], device="mps"),
        1.0,
        7,
        7,
        torch.ones(1, device="mps", dtype=torch.int32),
        threads=256,
    )
    assert_close(guarded, tensor([0.0] * 7 + [1.0], device="mps"))
    shader = Mock()
    shader.moments.side_effect = RuntimeError("dispatch failed")
    monkeypatch.setattr(adamp, "_mps_adamp_shader", lambda: shader)
    p.grad = torch.ones_like(p)
    before = p.detach().clone()
    with pytest.raises(RuntimeError, match="dispatch failed"):
        optimizer.step()
    shader.moments.assert_called_once()
    shader.statistics.assert_not_called()
    assert_close(p, before)


def test_adan():
    p, q = (nn.Parameter(torch.ones(1)) for _ in range(2))
    opt = optim.Adan([p, q], lr=0.1)
    for grad in (1.0, None, -1.0):
        p.grad = None if grad is None else tensor([grad])
        q.grad = torch.ones_like(q)
        opt.step()
    assert_close(p, tensor([0.94539815]))
    assert_close(opt.state[p]["prev_grad"], p.grad)
    assert opt.state[p]["step"] == 2
    p.grad.zero_()
    assert opt.state[p]["prev_grad"].item() == -1


def test_adan_betas_and_state():
    params = [nn.Parameter(torch.ones(2)) for _ in range(2)]
    betas = (0.8, 0.9, 0.95)
    optimizer = optim.Adan([
        {"params": [params[0]]},
        {"params": [params[1]], "betas": betas, "amsgrad": True},
    ])
    assert optimizer.param_groups[0]["betas"] == (0.98, 0.92, 0.99)
    assert optimizer.param_groups[1]["betas"] == betas
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()
    assert all(torch.all(param < 1) for param in params)
    assert "max_exp_avg_delta" in optimizer.state[params[1]]

    restored_params = [nn.Parameter(param.detach().clone()) for param in params]
    restored = optim.Adan([{"params": [param]} for param in restored_params])
    state = deepcopy(optimizer.state_dict())
    # The first group simulates an old checkpoint with a stale, zero previous gradient.
    del state["param_groups"][0]["amsgrad"]
    del state["param_groups"][0]["adan_version"]
    state["state"][0]["prev_grad"].zero_()
    state["state"][0]["step"] = tensor(state["state"][0]["step"])
    restored.load_state_dict(state)
    assert restored.param_groups[0]["amsgrad"] is False
    assert restored.param_groups[1]["betas"] == betas
    assert restored.param_groups[1]["amsgrad"] is True
    for param in restored_params:
        param.grad = torch.ones_like(param)
    params[1].grad.neg_()
    restored_params[1].grad.neg_()
    optimizer.step()
    restored.step()
    assert_close(restored_params, params)

    for kwargs in (
        {"lr": -1.0},
        {"eps": -1.0},
        {"weight_decay": -1.0},
        {"betas": (0.9, 0.99)},
        {"betas": (0.8, 0.9, 1.0)},
        {"betas": (0.8, -0.1, 0.99)},
    ):
        with pytest.raises(ValueError):
            optim.Adan(params, **kwargs)


def test_ademamix():
    p = nn.Parameter(tensor([1.0]))
    opt = optim.AdEMAMix([p], lr=0.1, betas=(0.5, 0.99, 0.5 ** (1 / 3)), alpha=2, alpha_warmup=2, beta3_warmup=2)
    p.grad = torch.ones_like(p)
    opt.step()
    assert_close(p, tensor([1 - 0.1 * (2 - 0.5**0.5)]))
    opt.step()
    assert_close(opt.state[p]["exp_avg_slow"], tensor([1 - 0.5 ** (1 / 3 + 0.5)]))


@pytest.mark.parametrize(("cls", "expected"), [(optim.Adan, 1 / 1.01), (optim.AdEMAMix, 0.99)])
def test_decoupled_decay(cls, expected):
    p = nn.Parameter(tensor([1.0]))
    p.grad = torch.zeros_like(p)
    opt = cls([p], lr=0.1, weight_decay=0.1)
    opt.step()
    assert_close(p, tensor([expected]))
    assert not opt.state[p]["exp_avg"].any()
