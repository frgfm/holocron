# Changelog

## Unreleased

### Compatibility

- `resnet152()` now uses 36 blocks in stage three. Older 86-block checkpoints are incompatible.
- ReXNet applies custom activations, normalization and dropout inside blocks. `bn_momentum` now takes effect and defaults to the previous effective value of 0.1. Use the original release to reproduce older custom configurations.
- `ScaleConv2d` now uses the requested odd kernel size. Use `kernel_size=3` for older weights. Invalid channel splits and even kernels raise `ValueError`.
- Remove the experimental `Scout` wrapper. Use `Lookahead` for fixed-rate synchronization.
- `PolyLoss(reduction="none")` preserves hard target shape and zeros ignored positions. Soft targets weight the whole Poly1 term. Half-precision logits use FP32 accumulation.
- `ClassBalancedWrapper` copies the criterion and requires a positive count for each class.
- Classification accuracy excludes ignored hard labels. Binary validation also rejects non-finite loss.
- Support PyTorch 2.16. Built-in and Hugging Face checkpoints saved in the format used before PyTorch 1.6 still load, and only tensors are accepted. The `coreml` extra requires PyTorch older than 2.16, because coremltools needs the removed `torch.jit.trace`.
- Trainer checkpoints now use the current PyTorch format. PyTorch 2.16 cannot resume from older ones: load them with an earlier version and save them again with `torch.save`.
- Require Pillow 13 or newer for its security fixes, and drop the `fastprogress` dependency.
- API template: `confidence` is now a softmax probability instead of an independent sigmoid score. Values are lower for the same image, so review any threshold you set.
- `RandomZoomOut` requires `0 < low <= high <= 1`. At `(1, 1)` it fits the image to the requested canvas.
- Classification MixUp uses the main process and draws permutations on the input device. The same seed can produce different batches.

### New features

- Export classifiers with static ONNX INT8 for ARM or x86 CPUs, or compress Core ML weights to 8 or mixed 4/8 bits.
- Add convolution-aware Muon, MuSGD, Lion and schedule-free AdamW to the optimizers and reference scripts.
- Add a model catalog: `list_models`, `get_model`, `get_model_info` and `list_checkpoints`.
- Build a checkpoint's preprocessing in one call with `checkpoint.transforms()`.
- Export `model_from_hf_hub` from `holocron.models`.
- Add experimental YOLO26 nano models for object detection and semantic segmentation, without pretrained weights.
- Add `ConvCTCRecognizer` and `PairwiseLayout` for compact document OCR.
- Load the RepViT authors' ImageNet weights with `pretrained=True`.
- Verify ONNX exports of all vision models on CPU, and export classifiers to Core ML.
- Support CPU, CUDA, and Apple Silicon MPS training. Reference recipes now default to `--device auto`; use `--device cpu` to retain the previous CPU default.
- Add opt-in AdamP Metal kernel fusion with ordinary fallback for unsupported configurations. Leave fusion disabled by default.

### Fixes

- `mobileone_s0` through `mobileone_s3` now load their Imagenette weights with `pretrained=True`. Earlier versions returned random weights.
- Correct AdamP projection and decay, Adan gradient history, AdaBelief variance and AdEMAMix decay. Resumed AdamP runs use the corrected rule.
- Batch adaptive updates, keep LARS and LAMB norm ratios on the device, and apply LARS clipping before momentum. Lookahead now shares the base optimizer's parameter groups with schedulers and mixed precision.
- Weight classification validation loss by sample count or class weight.
- Trainer: restore the full training state after `find_lr`, reject invalid losses in `check_setup` before updating weights, and restore the loss reduction after `plot_top_losses` fails.
- Trainer: let BatchNorm statistics update again after unfreezing.
- Give empty, matching Dice channels zero loss. Compute YOLOv4 box loss on matched pairs only.
- Lookahead: save and restore complete checkpoints.

### Performance and typing

- Speed up AdamP on CUDA by batching moment and vector updates.
- Import `huggingface_hub` and `matplotlib` only when needed, which makes `import holocron` faster.
- Speed up `prefix_beam_decode` by 20 to 25% on a 64-line batch.
- Ship the `py.typed` marker so type checkers read the package's annotations.

## v0.3.0 (2026-10-03)
Release note: [v0.3.0](https://github.com/frgfm/Holocron/releases/tag/v0.3.0)

- Require Python 3.11 or newer and update the PyTorch, torchvision, Hugging Face Hub, and Pillow requirements.
- Add ConvNeXt, MobileOne, RepViT, character classifiers, and CTC text recognition, with expanded classification checkpoints and reference training tools.
- Add Adan and AdEMAMix, gradient accumulation, dataset analysis, and ONNX export and latency utilities.
- Secure remote checkpoint loading and restore UNet-family segmentation training and RepViT deployment conversion correctness.
- Repair YOLOv4 target assignment, BCE/CIoU losses, prediction initialization, AMP box geometry, and custom-anchor checkpoint loading.
- Correct shared confidence filtering, class-aware NMS, and detection evaluation matching while preserving YOLOv1/v2 loss behavior.
- Add a reproducible YOLOv4 CPU learning diagnostic with a frozen pretrained backbone, finite-gradient checks, normal-inference acceptance, and a saved checkpoint. Full CUDA/VOC training of the repaired implementation remains pending; YOLOv3 remains unimplemented as a detector.
- Expose detection LR finder bounds and progress, plot the complete recorded range, and make CodeCarbon quiet by default with `--verbose-codecarbon` available.

## v0.2.1 (2022-07-16)
Release note: [v0.2.1](https://github.com/frgfm/Holocron/releases/tag/v0.2.1)

## v0.2.0 (2022-02-05)
Release note: [v0.2.0](https://github.com/frgfm/Holocron/releases/tag/v0.2.0)

## v0.1.3 (2020-10-27)
Release note: [v0.1.3](https://github.com/frgfm/Holocron/releases/tag/v0.1.3)

## v0.1.2 (2020-06-21)
Release note: [v0.1.2](https://github.com/frgfm/Holocron/releases/tag/v0.1.2)

## v0.1.1 (2020-05-12)
Release note: [v0.1.1](https://github.com/frgfm/Holocron/releases/tag/v0.1.1)

## v0.1.0 (2020-05-11)
Release note: [v0.1.0](https://github.com/frgfm/Holocron/releases/tag/v0.1.0)
