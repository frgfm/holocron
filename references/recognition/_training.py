# Copyright (C) 2019-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Shared optimization and input staging for the OCR recipes."""

import argparse
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import torch

from references.recognition.data import required_frames


def add_options(parser, *, resize=False):
    parser.add_argument("--device", default="auto", help="cpu, cuda, cuda:N, mps, or auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="mixed precision on CUDA")
    if resize:
        parser.add_argument(
            "--progressive", action=argparse.BooleanOptionalAction, default=True, help="grow input size"
        )


def merge_fonts(base, *corpora):
    # Record new families so later tuning cannot reserve a previously used font.
    held = set(base["held_out"])
    fonts = base["fonts"]
    for corpus in corpora:
        if corpus is None:
            continue
        held.update(corpus.recipe["configuration"]["held_out"])
        fonts.extend(f for f in corpus.recipe["fonts"] if f not in fonts)
    if any(f["family"] in held for f in fonts):
        raise ValueError("a training font belongs to the held-out split")
    base["held_out"] = sorted(held)
    return held


class TrainingStep:
    def __init__(self, model, lr, *, amp=True, groups=None, weight_decay=0.01):
        device = next(model.parameters()).device
        cuda = device.type == "cuda"
        self.dtype = torch.float32
        if cuda and amp:
            with torch.cuda.device(device):
                self.dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
                )
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(groups or self.params, lr=lr, weight_decay=weight_decay, fused=cuda)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=self.dtype == torch.float16)

    def forward(self):
        self.optimizer.zero_grad(set_to_none=True)
        return torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype != torch.float32)

    def backward(self, loss, clip=5.0):
        self.scaler.scale(loss).backward()
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("non-finite OCR training loss")
        self.scaler.unscale_(self.optimizer)
        if clip:
            # FP16 overflows are recoverable. The scaler skips the step and lowers its scale.
            torch.nn.utils.clip_grad_norm_(self.params, clip, error_if_nonfinite=not self.scaler.is_enabled())
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return value, self.scaler.get_scale() >= scale


def prefetch(stream, depth=1):
    # Keep a single producer and a bounded number of CPU batches in flight.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = deque(pool.submit(next, stream, None) for _ in range(depth))
        while (item := pending.popleft().result()) is not None:
            pending.append(pool.submit(next, stream, None))
            yield item


def ctc_loss(probabilities, lengths, texts, codec):
    if any(required_frames(t) > n for t, n in zip(texts, lengths.tolist(), strict=True)):
        raise ValueError("rendered width is too short for CTC including repeated characters")
    # MPS has no CTC kernel. The CPU transfer preserves gradients.
    if probabilities.device.type == "mps":
        probabilities = probabilities.cpu()
    return torch.nn.functional.ctc_loss(
        probabilities.float(),
        codec.encode("".join(texts)).to(probabilities.device, non_blocking=True),
        lengths,
        torch.tensor(list(map(len, texts))),
        blank=0,
    )


def blend(initial, tuned, weight):
    for key, tensor in tuned.items():
        if tensor.is_floating_point():
            torch.lerp(initial[key], tensor, weight, out=tensor)


@contextmanager
def calibration(model, momentum=None):
    # A cumulative average replaces stale statistics after weight averaging.
    norms = {m: m.momentum for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)}
    for layer in norms:
        if momentum is None:
            layer.reset_running_stats()
        layer.momentum = momentum
    try:
        with torch.no_grad():
            yield
    finally:
        for layer, previous in norms.items():
            layer.momentum = previous


def cosine(optimizer, steps, *, warmup=False):
    ramp = min(250, steps // 10) if warmup else 0

    def rate(step):
        if step < ramp:
            return max(0.04, (step + 1) / ramp)
        progress = (step - ramp) / (steps - ramp)
        return 0.55 + 0.45 * math.cos(math.pi * progress)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, rate)


def optimize(model, loss_fn, lr, steps, stage, *, warmup=False, update_stats=True, groups=None, amp=True):
    update = TrainingStep(model, lr, amp=amp, groups=groups)
    schedule = cosine(update.optimizer, steps, warmup=warmup)
    model.train(update_stats)
    # Average the joint fit during the final quarter. Keep the latest normalization buffers.
    average = torch.optim.swa_utils.AveragedModel(model) if stage == "joint" and steps >= 40 else None
    started = time.monotonic()
    history = []
    total = skipped = 0
    for step in range(1, steps + 1):
        with update.forward():
            loss = loss_fn(model)
        value, applied = update.backward(loss)
        if applied:
            schedule.step()
            if average is not None and step >= 0.75 * steps and (step == steps or step % (steps // 40) == 0):
                average.update_parameters(model)
        else:
            skipped += 1
        total += value
        if step % 200 == 0 or step == steps:
            summary = {
                "stage": stage,
                "step": step,
                "loss": total / ((step - 1) % 200 + 1),
                "precision": str(update.dtype),
                "skipped": skipped,
                "seconds": time.monotonic() - started,
            }
            print(json.dumps(summary), flush=True)
            history.append(summary)
            total = 0.0
    if average is not None and average.n_averaged:
        model.load_state_dict(average.module.state_dict())
    return history
