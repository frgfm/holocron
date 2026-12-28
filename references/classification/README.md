# Image classification

Since I do not own enough computing power to iterate over ImageNet full training, this section involves training on a subset of ImageNet, called [Imagenette](https://github.com/fastai/imagenette).

## Getting started

Follow the [shared installation instructions](../README.md#installation). Run the commands below from `references/classification`.

Use `--val-cache-mib 65` to reuse up to 65 MiB of validation batches in host RAM. At 224 px on CUDA,
each batch of 32 needs 32 MiB of pinned memory plus labels, so two fit. Workers and prefetching use
extra RAM. Caching is off by default.

Download [Imagenette](https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz) and extract it where you want

```bash
wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar -xvzf imagenette2-320.tgz
```

Use `--pretrained` for transfer. Matching weights keep their classifier. New classes get a fresh projection. Train and validation labels must agree.

```
uv run --project ../.. --no-sync python train.py imagenette2-320/ --arch darknet53 --lr 5e-3 -b 32 -j 16 --epochs 40 --opt adamp --sched onecycle
```

For limited RAM, `-j 0` disables workers. Without random erasing, workers queue bytes and normalization runs once per batch. MixUp now samples in the main process instead of loader workers. CUDA also draws permutations on the GPU. Both changes can alter seeded batches.

## Synthetic character classification

From the repository root, prepare the checksum-verified starter fonts once:

```shell
uv run --python 3.12 scripts/prepare_fonts.py \
  --output /tmp/holocron-fonts --quiet
```

Generate and inspect fresh augmented samples without starting training:

```shell
uv run --python 3.12 --extra training \
  references/classification/train_characters.py \
  --font-dir /tmp/holocron-fonts \
  --manifest references/fonts/latin-starter.json \
  --show-samples /tmp/character-samples.png
```

Run a small CPU smoke training job:

```shell
uv run --python 3.12 --extra training \
  references/classification/train_characters.py \
  --font-dir /tmp/holocron-fonts \
  --manifest references/fonts/latin-starter.json \
  --device cpu --workers 0 --epochs 1 \
  --image-size 32 --render-size 64 \
  --samples-per-epoch 256 --batch-size 32
```

Measure live-image DataLoader throughput after worker warm-up:

```shell
uv run --python 3.12 --extra training \
  references/classification/train_characters.py \
  --font-dir /tmp/holocron-fonts \
  --manifest references/fonts/latin-starter.json \
  --benchmark-loader
```

`--render-size` controls glyph rasterization resolution; `--image-size` controls the final model input resolution. To expand the corpus, prepare another local manifest and directory and pass those paths to the same script—no Python changes are needed. Training itself never downloads data or fonts.

`--arch alexnet` reuses TorchVision's AlexNet feature stack with a compact task head; use image size 64 or larger.

## Personal leaderboard

The updated list of available checkpoints can be found in the [documentation](https://docs.fgfm.dev/holocron/reference/models/models/#available-checkpoints).

For character pretraining that transfers directly into line and page OCR, see the [recognition experiment](../recognition/README.md).
