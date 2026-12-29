# Running experiments

All relative paths resolve from your working directory. Use a [built-in recipe](../srgan/configs) by name (for example, `srgan-x4`) or a custom YAML path.
The [Config definition](../srgan/config.py) contains the complete field list and defaults.

## Inputs

Install `.[train]` for the full workflow or `.[data]` for PSNR and SSIM evaluation. The recipes pin the
following Parquet snapshots. Hugging Face handles downloading and the local Arrow cache. OpenCV decodes
the embedded bytes for each requested sample.

| Source | Split | Revision | Columns |
| --- | --- | --- | --- |
| [ImageNet][imagenet] | `validation` | `2eeae33e131bf1db85641c447f20e2a5575480d1` | `filename`, `image` |
| [Set5][set5] | `test` | `dc763738f41206a7f195831e50f0cf16a4abd051` | `filename`, `scale`, `degradation`, `lr`, `gt` |
| [Set14][set14] | `test` | `8dda982e72f45629547286319c2d10c7fd393d53` | `filename`, `scale`, `degradation`, `lr`, `gt` |
| [BSD100][bsd100] | `test` | `fd7f0f514e6ca10583505ecafc6af7e74d4d6af0` | `filename`, `scale`, `degradation`, `lr`, `gt` |

[imagenet]: https://huggingface.co/datasets/ChangyuLiu/ImageNet/tree/2eeae33e131bf1db85641c447f20e2a5575480d1
[set5]: https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051
[set14]: https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53
[bsd100]: https://huggingface.co/datasets/ChangyuLiu/BSD100/tree/fd7f0f514e6ca10583505ecafc6af7e74d4d6af0

The reader expects image structs containing encoded `bytes` and plain filenames without directory components.
Point `dataset` at the repository or the local snapshot root. The reader looks in its `data/` subdirectory.
The pinned snapshots have the following layout.

```text
ImageNet/data/validation-00000-of-00003.parquet
ImageNet/data/validation-00001-of-00003.parquet
ImageNet/data/validation-00002-of-00003.parquet
Set5/data/test-00000-of-00001.parquet
Set14/data/test-00000-of-00001.parquet
BSD100/data/test-00000-of-00001.parquet
```

The filename contains the split, a zero-based five-digit index and the total shard count. Even a single
shard needs its index and count. Root-level files and unnumbered names such as `data/test.parquet` are
unsupported. An incomplete sequence or a mismatched count fails before training starts.

The reader validates the required columns, unique filenames within each scale and the LR/GT dimensions.
The supplied recipes require 5, 14 and 100 bicubic pairs for Set5, Set14 and BSD100 respectively.
For a different benchmark, set `degradation` to the label in its rows and optionally provide a positive
`expected_count` at the selected scale. Matching LR/GT dimensions and the numbered Parquet layout are still required. The stored 3× pairs are
available for data inspection. Models support 2×, 4× and 8×.

### Local snapshots

In a copy of a recipe, replace the dataset entries with local snapshot directories and remove their
`revision` fields. Keep the split names from the Parquet filenames. Other sections can stay unchanged.

```yaml
data:
  train:
    dataset: /data/ImageNet
    split: validation
  batch_size: 16
  patch_size: 96
  workers: 4
  prefetch_factor: 2
  validation_batch_size: 8

evaluation:
  selection_metric: lpips
  y_only: true
  benchmarks:
    - dataset: /data/Set5
      degradation: bicubic
      expected_count: 5
      split: test
    - dataset: /data/Set14
      degradation: bicubic
      expected_count: 14
      split: test
    - dataset: /data/BSD100
      degradation: bicubic
      expected_count: 100
      split: test
```

Run `srgan train` or `srgan evaluate` directly. Each command resolves its own snapshots and checks
the split and schema on load. Images are decoded as they are read. For evaluation, the recipe's
`model.scale` selects the pairs to validate. Once the required snapshots are cached, set
`HF_HUB_OFFLINE=1` to reuse them offline. TorchVision weights have a separate cache.

### Training and validation

The ImageNet classification split is called `validation`. All 4,891 originals in the pinned snapshot
belong to the training pool. A custom training split must contain at least one global batch.

Each training crop is determined by the seed, epoch and filename. Crops preserve the original orientation.
Short axes are extended by repeating edge pixels. OpenCV decodes BGR and the loader converts it to RGB
before batching. Workers send uint8 targets. The training device normalizes both resolutions to [0, 1]
and generates the low-resolution input with antialiased bicubic filtering in FP32. A 96 × 96 target gives a
48 × 48, 24 × 24 or 12 × 12 input.

Validation and standalone evaluation use the same stored LR and GT pairs at the requested scale.
Each epoch evaluates all 119 pairs in the default benchmarks. Each rank decodes its pairs once and
caches full images in host memory, grouping them by dataset, height and width. Standalone evaluation
reads one pair at a time.

## Recipes

| Section | Behavior |
| --- | --- |
| `model` | Set the stage, scale, channels, residual blocks and initial weights. Published generators use 64 channels and 16 blocks. |
| `data` | Set the source, batch sizes, workers, prefetch and patch size. The patch size must be divisible by the scale. |
| `train` | Set epochs, seed, logging interval, EMA decay and buffer policy. |
| `optimizer` | Adam uses `lr` and `eps` (1e-8 at 4×, 1e-4 at 2× and 8×). Each milestone multiplies the learning rate by `gamma`. |
| `loss` | SRResNet uses pixel MSE. SRGAN uses VGG content and adversarial losses with the pixel term disabled. |
| `evaluation` | `selection_metric` selects `best.pt`, `benchmarks` lists validation datasets and `y_only` sets the PSNR and SSIM color space. |

### Two-stage training

The 4× recipes follow [Ledig et al., Sections 2.2 and 3.2–3.4](https://arxiv.org/pdf/1609.04802#page=6).
The project also provides 2× and 8×, uses the pinned ImageNet subset and keeps RGB targets in [0, 1].
Each recipe specifies fixed epoch counts and uses the global batch size across ranks.

With 4,891 training images and a batch size of 16, each epoch has 305 full batches.
The sampler shuffles the data each epoch and drops the last 11 images of that permutation.
For the default recipes, each phase rounds its target batch count up to whole epochs.

| Phase | Target updates | Epochs | Scheduled batches | Adam learning rate |
| --- | ---: | ---: | ---: | ---: |
| SRResNet | 1,000,000 | 1–3,279 | 1,000,095 | 1e-4 |
| SRGAN before decay | 100,000 | 1–328 | 100,040 | 1e-4 |
| SRGAN after decay | 100,000 | 329–656 | 100,040 | 1e-5 |

If the dataset size or global batch size changes, recompute the budgets with
`ceil(target_updates / floor(rows / batch_size))` per phase. Set `train.epochs` to the sum
of the phase lengths and `optimizer.milestones` to the completed epochs before each decay.
AMP may skip optimizer steps. Check the accepted update counts in `metrics.csv`.

Pretrain SRResNet using pixel MSE on unclipped predictions. For a two-stage run, pass the matching
`best.pt` (highest PSNR) or `generator.pt` (final epoch) to `--initial-weights` or set `model.initial_weights`.
The supplied YAML points to the published SRResNet weights. The two SRGAN optimizers share the same schedule.

For each adversarial batch the trainer requests one generator and one discriminator update. Generated
RGB samples are clipped to [0, 1] before VGG19 and the discriminator. The frozen TorchVision VGG19
uses ImageNet RGB mean and standard deviation and includes the ReLU following conv5_4.
The feature term is `MSE(relu5_4(SR), relu5_4(GT)) / 12.75²`. This applies the feature scale from
Section 3.2 to both maps. The generator adds `0.001 × BCEWithLogits(D(SR), 1)` to that term.
The discriminator's parameters and BatchNorm buffers are frozen while training the generator.
The classifier receives the 6 × 6 feature map directly for 96 × 96 crops.

### Training performance

The training loop selects optimizations automatically.
Tune throughput and memory use with the numeric settings below.

| Field | Default | Meaning |
| --- | ---: | --- |
| `data.batch_size` | 16 | Total number of patches per step across all processes |
| `data.workers` | 4 | Persistent loader processes per rank. Zero loads data in the training process |
| `data.prefetch_factor` | 2 | Batches queued by each worker when workers are active |
| `data.validation_batch_size` | 8 | Maximum number of equal-size validation pairs per rank |
| `train.log_interval` | 100 | Log global step 1 and every multiple of this interval |

CUDA training uses pinned host batches, channels-last convolutions, mixed precision with gradient scaling
and fused Adam. cuDNN tunes the fixed training shapes. On CUDA devices with compute capability 7.0 or
higher and Triton installed, PyTorch compiles the generator, discriminator and content loss as needed.
The first steps can take longer to compile. CPU training uses eager FP32. Validation and benchmark scoring
use the unwrapped generator in FP32.

When using the Python API in a script, put the call to `train()` inside an `if __name__ == "__main__":` guard
so spawned workers can import the script safely.

### Distributed training

Launch one process per GPU with `torchrun`. The same commands work for SRResNet and SRGAN.

```shell
torchrun --standalone --nproc-per-node=2 --module srgan train --config srresnet-x4 --device cuda
```

CUDA ranks use NCCL and select their device from `LOCAL_RANK`. CPU ranks use Gloo. The global batch size
must be divisible by the process count. For example, two ranks receive eight patches each with a batch of 16.
Each rank keeps local BatchNorm statistics during training. Before validation, ranks synchronize buffers from
rank zero. They partition each benchmark without padding and sum its scores and image counts across ranks.
Only rank zero writes logs and model files. Make the same inputs and resume path visible to every rank.

### Checkpoint selection

At the end of each epoch, the trainer computes a per-image mean for each dataset in `evaluation.benchmarks`
and averages those means with equal weight. Set5, Set14 and BSD100 each contribute one third by default.
SRResNet maximizes mean PSNR and SRGAN minimizes mean LPIPS. With LPIPS enabled, both extrema are tracked independently.
These datasets participate in selection. Use separate data for an independent test of the selected checkpoint.
Use `train.ema_decay: null` to disable EMA. With EMA active, validation and generator exports use the
averaged parameters. By default the live BatchNorm running statistics are copied at each accepted generator
update. Set `train.ema_buffers` to `true` to include buffers in averaging.

## Artifacts

Each fresh run creates `results/train/<recipe-name>/<timestamp>/`.

| File | Contents |
| --- | --- |
| `config.yaml`, `environment.json` | Original recipe and environment, including the Git revision when available |
| `history.jsonl` | One UTC timestamp, starting epoch, resolved configuration and environment per launch |
| `data.json` | Training and benchmark sources, splits, resolved revisions, shard hashes and image counts |
| `metrics.csv`, `tensorboard/` | Epoch scores, optimizer update counts in CSV and training losses in TensorBoard |
| `best.pt` | Generator selected by the configured metric |
| `best_psnr.pt`, `best_lpips.pt` | Best generator for each measured selection metric |
| `generator.pt`, `discriminator.pt` | Final networks, including the discriminator only when trained |
| `last.pt` | Full state for the next epoch, including optimizer, scheduler, scaler, EMA and random streams as applicable |

`step` counts processed batches. `generator_updates` and `discriminator_updates` count successful optimizer
steps, which may differ when AMP skips an update. Standalone exports contain the network kind, architecture and parameters.
A single background writer commits the CPU snapshot to `last.pt` by atomic replacement before updating best weights
and CSV rows. The training snapshot includes per-rank random states, the history of validation rows and
up to two best generator snapshots. Allow extra host and disk space for these snapshots. The trainer checks the
pending write before saving another epoch and before returning.

## Resume

Set `train.epochs` to the desired total, above the number of completed epochs. Replace `RUN` with the
timestamp. A target at or below the completed epoch count leaves all run files unchanged.
Resuming after an interruption repeats any unfinished epoch. The checkpoint restores the CSV and
best weights, including a missing or partially written export. TensorBoard tracks training by global batch step
and validation by epoch in separate timelines. Resume discards stale events beyond the recovery point.

The original recipe, environment and data manifest are preserved. Each accepted launch appends to `history.jsonl`.
The example below resumes an interrupted run. To extend a finished run, increase `train.epochs` in a copy
of the original recipe and pass that copy to `--config` instead.

```shell
srgan train --config results/train/srgan-x4/RUN/config.yaml --resume results/train/srgan-x4/RUN/last.pt
srgan evaluate --config srgan-x4 --weights results/train/srgan-x4/RUN/best.pt --lpips
```

The checkpoint takes priority over `model.initial_weights`. Keep the device type and process count the same.
For distributed runs, use the same `torchrun` launch prefix and provide `--resume` with the shared checkpoint.
You may change the target epoch, logging interval, worker count, prefetch factor and validation batch size.
The crop sequence is independent of worker scheduling. Resume checks the training source, validation benchmarks,
shard hashes and training settings. If you supplied a custom feature extractor, pass it again
with the same module representation and weights.

Runs that reserved ImageNet images for validation used a different training pool and selection metric history.
Start a fresh run with the new recipes. Standalone generator weights remain usable for initialization.

## Evaluation protocol

The [benchmark table](../README.md#benchmark-results) reports Set5, Set14 and BSD100 scores for the v1.0.0 generators.
For a new run, pass its exported weights explicitly. Evaluate one model at a time on a machine with
enough memory for full-image inference. The prediction command has a separate tiled mode.

1. Run one FP32 forward pass per full LR image in evaluation mode, without tiling or self-ensemble. Use the matching GT crop for each scale.
2. Remove 2, 4 or 8 pixels from each edge of both output and target, according to scale. Convert both images to BT.601 luminance.
3. Compute PSNR on normalized floating-point Y values with an MSE offset of 1e-8. For SSIM, round Y to 8-bit intensities
   and use a valid 11 × 11 Gaussian window with sigma 1.5. Compute the local moments in float64 to preserve precision on flat patches.
4. Average each metric over the 5, 14 or 100 images in each benchmark separately. Round only the final means to two decimals for PSNR and four for SSIM.

These are PyTorch metrics. The paper used Daala and a human opinion study. The project does not
claim numerically identical Daala results or report human ratings for these recipes.

Optional `--lpips` uses LPIPS v0.1 with the SqueezeNet backbone on the full RGB images scaled to
[-1, 1]. It uses neither the luminance transform nor the border crop. Saved images use rounded
8-bit RGB, so recomputing floating-point scores from those files can give different results.

After `srgan download all`, the following example reports the benchmark measurements one model at a time.

```python
from srgan import evaluate, load_config

for scale in (2, 4, 8):
    for model in ("srresnet", "srgan"):
        config = load_config(f"{model}-x{scale}")
        scores = evaluate(config)
        for dataset, values in scores["datasets"].items():
            print(config.name, dataset, f"{values['psnr']:.2f} dB", f"{values['ssim']:.4f}")
```

The Python return value and CLI JSON contain `datasets` for the individual results and `mean` for the equal-weight averages.
With `--output results/evaluation/srgan-x4`, predictions go into separate `Set5/`, `Set14/` and `BSD100/` directories under that path.
