# Local classification experiments

JSON submits the existing classification benchmark. The contract adds identity
and lifecycle records. CLI `--benchmark` also measures inference.

```sh
uv sync --locked
uv run --no-sync python -m references.classification.experiment CONFIG.json runs/TRIAL
```

## Input v1

See [the example](https://github.com/frgfm/Holocron/blob/main/references/classification/experiment.example.json).
Paths resolve from CONFIG. TRIAL resolves from the working directory and must not
exist, including as a symlink. `runs/` is Git-ignored. Unknown fields/versions,
invalid values and unsupported limits are rejected before training.

| Field | Meaning |
| --- | --- |
| `schema_version` | Required; `1` |
| `recipe` | Required; CLI names/defaults; required `data_path` contains ImageFolder `train/` and `val/` |
| `initialization` | Required; null for random weights or a local checkpoint path; strict weights-only loading |
| `deployment_target` | Required; null or description; separate from training `recipe.device`, never measured |
| `test_split` | Optional held-out ImageFolder path; hashed only, never decoded or used for training/selection |

Recipe keys: `data_path`, `arch`, `device`, `seed`, `epochs`, `lr`, `batch_size`,
`workers`, `grad_acc`, `opt`, `sched`, `warmup_steps`, `bn_update_steps`, `weight_decay`, `norm_wd`, `label_smoothing`,
`mixup_alpha`, `amp`, `train_crop_size`, `val_resize_size`, `val_crop_size`,
`random_erase`, `wb`, `name`. Models use the classification catalog; preprocessing
uses the existing Imagenette RGB/augment/crop/normalize recipe. Epochs are the only
budget. Schedulers: `cosine` or `onecycle` (`div_factor=100`, `pct_start=0.1`; ten updates rejected).
With `"opt": "schedulefree"`, [schedule-free AdamW](../reference/optim.md#holocron.optim.AdamWScheduleFree)
ignores `sched`. Use `warmup_steps` for linear warmup and `bn_update_steps` to limit BatchNorm refresh batches.
W&B needs optional training dependencies. Seed covers Python, NumPy and PyTorch;
identical bits across runtimes are not promised.

## Output v1

| File | Contents |
| --- | --- |
| `config.json` | Resolved inputs |
| `provenance.json` | Source revision/dirty state before trial creation, packages, actual transforms, supported evaluation preprocessing, data/init hashes, optimizer defaults |
| `data.json` | Matching class mapping, exact split membership and raw-byte SHA-256 hashes; content shared across splits rejected |
| `progress.jsonl` | Append-only validation epoch events; no intra-epoch heartbeat |
| `result.json` | Native benchmark runtime/recipe/data/models plus versioned state, timestamps, elapsed time, epoch, actual device, error/traceback and exit code |
| `checkpoint.pth` | Selected weights; atomic saves preserve the prior file on failure; optimizer/scheduler/RNG state absent, not fully resumable |

`models[0]` separates `final_epoch`/`final_metrics` from `selected_epoch`/
`selected_metrics` and records `checkpoint`/`checkpoint_sha256`. Minimum validation
loss selects; ties keep the earlier epoch. `metrics_split`/`metric_directions` label
loss as minimize and acc1/acc5 as maximize (fractions; acc5 needs five classes).
Non-finite validation loss fails. Available metrics/checkpoints survive failure.

| State | Meaning / exit code |
| --- | --- |
| `running` | Setup/training; not proof of liveness |
| `completed` | All requested epochs and a selected checkpoint; 0 |
| `failed` | Setup/training/tracking exception re-raised; 1 |
| `interrupted` | KeyboardInterrupt 130, SIGTERM 143, or Python's SystemExit code |

Split hashes use ordered sample JSON, UTF-8, sorted keys, separators `(',', ':')`;
roots/mapping are separate. Initial weights hash sorted `[name, dtype, shape]` JSON
and contiguous CPU tensor bytes. Re-encoded duplicates are not detected. Data/source
are not snapshotted; absent Git metadata is null. Abrupt kills/storage failures may
leave `running` or partial progress. Verify checkpoint hashes before use.
Training does not download weights, resume full state, enforce wall time, search or measure deployment latency.

## Export the selected checkpoint

Completed trials can produce a [frozen ONNX deployment bundle](deployment.md)
without writing labels, image manifests, reference logits or export configuration by hand:

```sh
uv sync --locked --extra scripts
uv run --no-sync python scripts/export_trial.py runs/tiny-trial /tmp/tiny-bundle
uv run --no-sync python /tmp/tiny-bundle/scripts/eval_deployment.py /tmp/tiny-bundle /tmp/tiny-results
```

The exporter verifies and loads the **selected** checkpoint with `weights_only=True`,
even when the final epoch differs. It copies the recorded validation images in their
original order and checks their hashes. Class indices determine label order. Only
INT8 ONNX calibration reads training images. Test images stay untouched. New files in the source dataset
are not added to the recorded membership. Validation paths must resolve within the
recorded validation directory.

Supported preprocessing is the reference's RGB, bilinear short-edge resize, square
center crop and FP32 Imagenette normalization. Trials record this from the actual
validation transforms. Missing metadata, ambiguous or unsupported transforms, changed
checkpoint/image bytes and inconsistent records fail before a bundle is published.
Older trials without this metadata must be rerun; transform descriptions alone do not
prove their behavior. Export also checks that replay preprocessing matches the reference
on every validation image, generates PyTorch logits and verifies the exported models.

The bundle includes the checkpoint, trial records and a single `onnx-fp32` case by default.
Use [`--target arm64`, `--target x86_64` or `--coreml all`](deployment.md#check-quantized-classifiers)
to compare quantized exports with their floating-point baseline. The bundle uses
all validation samples for replay; this is not a held-out test score. Existing output
paths are refused, and failures leave no partial bundle. Keep bundles outside Git.
For an architecture supplied by Python code, call
`scripts.export_trial.export_trial(trial, output, model=my_module)` with an ordinary
`torch.nn.Module`; the function loads the selected weights and moves the module to CPU
FP32 evaluation mode. No model provider registration is needed.

## Offline CPU example

Use a fresh trial name:

```sh
mkdir -p runs
cp references/classification/experiment.example.json runs/tiny.json
uv run --no-sync python - <<'PY'
from pathlib import Path
from PIL import Image
for i, split in enumerate(("train", "val", "test")):
    for j, label in enumerate(("dark", "light")):
        root = Path("runs/tiny-data") / split / label
        root.mkdir(parents=True, exist_ok=True)
        for sample in range(2):
            Image.new("RGB", (40, 40), (i * 60 + j * 20 + sample, 30, 90)).save(root / f"{sample}.png")
PY
OMP_NUM_THREADS=2 uv run --no-sync python -m references.classification.experiment runs/tiny.json runs/tiny-trial
uv run --no-sync python -m json.tool runs/tiny-trial/result.json
```
