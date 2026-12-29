# Running experiments

All relative paths resolve from your working directory. Each recipe in [configs](../configs) works for training and evaluation.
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

[imagenet]: https://huggingface.co/datasets/ChangyuLiu/ImageNet/tree/2eeae33e131bf1db85641c447f20e2a5575480d1
[set5]: https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051
[set14]: https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53

The reader expects image structs containing encoded `bytes` and plain filenames without directory components.
Store numbered shards under `data/`, for example `data/test-00000-of-00001.parquet`. A single
`data/test.parquet` also works. The reader checks the shard sequence, required columns, unique filenames
within each scale and the LR/GT dimensions. Set5 and Set14 require 5 and 14 bicubic pairs respectively at
the requested scale. The stored 3× pairs are available for data inspection. Models support 2×, 4× and 8×.

### Local snapshots

In a copy of a recipe, replace the dataset entries with local snapshot directories and remove their
`revision` fields. Keep the split names from the Parquet filenames. Other sections can stay unchanged.

```yaml
data:
  train:
    dataset: /data/ImageNet
    split: validation
  holdout: 100
  batch_size: 16
  patch_size: 96
  workers: 4

evaluation:
  selection_metric: lpips
  y_only: true
  benchmarks:
    - dataset: /data/Set5
      split: test
    - dataset: /data/Set14
      split: test
```

Run `srgan train` or `srgan evaluate` directly. Each command resolves its own snapshots and checks
the split and schema on load. Images are decoded as they are read. For evaluation, the recipe's
`model.scale` selects the pairs to validate. Once the required snapshots are cached, set
`HF_HUB_OFFLINE=1` to reuse them offline. TorchVision weights have a separate cache.

### Training and validation

The ImageNet classification split is called `validation`. For super-resolution, the reader orders its
4,891 originals by SHA-256 of the UTF-8 filename. The first `data.holdout` filenames form a fixed validation
set across seeds, scales and stages. The default leaves 4,791 training and 100 validation originals.
The split separates filenames within this run. It gives no guarantee about the training history of
externally supplied weights.

For training, the reader samples a square crop per original, rotates it by a multiple of 90° and optionally
flips it horizontally. It pads short axes by repeating edge pixels. Cropping takes place on uint8 pixels
before RGB conversion and normalization. Antialiased bicubic downsampling generates the LR image. A 96 × 96
target gives a 48 × 48, 24 × 24 or 12 × 12 input. Incomplete training batches are dropped.

For validation, each held-out original yields one centered square with no random augmentation. Its side
is the shorter axis rounded down to a multiple of eight and limited to 64–256 pixels, with edge extension
if needed. The same downsampler generates the LR input. Standalone benchmarks instead read their supplied
LR and GT bytes at the requested scale.

## Recipes

| Section | Behavior |
| --- | --- |
| `model` | Set the stage, scale, channels, residual blocks and initial weights. Published generators use 64 channels and 16 blocks. |
| `data` | Set the training source, holdout count, batch size, workers and patch size. The patch size must be divisible by the scale. |
| `train` | Set epochs, seed, AMP, compilation, logging interval, EMA decay and buffer policy. AMP runs on CUDA. |
| `optimizer` | Adam uses `lr` and `eps` (1e-8 at 4×, 1e-4 at 2× and 8×). Each milestone multiplies the learning rate by `gamma`. |
| `loss` | SRResNet uses a positive pixel weight alone. SRGAN requires at least one positive weight. |
| `evaluation` | `selection_metric` selects `best.pt`, `benchmarks` lists standalone datasets and `y_only` sets the PSNR and SSIM color space. |

Reserve at least one validation image and leave at least one full training batch after the holdout.
The SRGAN recipes weight pixel MSE and VGG feature MSE at 1 each and the adversarial objective at 0.001.

The generator returns raw RGB predictions. Pixel MSE uses them directly so gradients reach out-of-range
pixels. The VGG19 and discriminator inputs are clipped to [0, 1]. VGG19 features end at conv5_4 before
ReLU. A zero content or adversarial weight skips construction of the corresponding network. The
discriminator keeps its BatchNorm statistics fixed during the generator update. Adaptive pooling preserves
the 6 × 6 classifier input used by the published 96 × 96 model.

### Checkpoint selection

Training selects checkpoints using only the fixed ImageNet holdout. SRResNet defaults to maximizing
PSNR and SRGAN to minimizing LPIPS. With LPIPS enabled, both extrema are tracked independently.
Use `train.ema_decay: null` to disable EMA. With EMA active, validation and generator exports use the
averaged parameters. By default the live BatchNorm running statistics are copied at each accepted generator
update. Set `train.ema_buffers` to `true` to include buffers in averaging.

## Artifacts

Each fresh run creates `results/train/<recipe-name>/<timestamp>/`.

| File | Contents |
| --- | --- |
| `config.yaml`, `environment.json` | Effective recipe, Python, libraries, device and Git revision when available |
| `data.json` | Training source, split, resolved revision, shard hashes, counts and validation filenames |
| `metrics.csv`, `tensorboard/` | Epoch scores, optimizer update counts in CSV and training losses in TensorBoard |
| `best.pt` | Generator selected by the configured metric |
| `best_psnr.pt`, `best_lpips.pt` | Best generator for each measured selection metric |
| `generator.pt`, `discriminator.pt` | Final networks, including the discriminator only when trained |
| `last.pt` | Full state for the next epoch, including optimizer, scheduler, scaler, EMA and random streams as applicable |

`step` counts processed batches. `generator_updates` and `discriminator_updates` count successful optimizer
steps, which may differ when AMP skips an update. The inference files retain the `srgan.weights.v1` format.
The `srgan.training.v2` checkpoint includes the new split and loss settings. Older training checkpoints
cannot resume under this protocol. Use a standalone generator as `model.initial_weights` for a new run.

## Resume

Set `train.epochs` to the desired total, above the number of completed epochs. Replace `RUN` with the
timestamp. Resuming after an interruption repeats any unfinished epoch.

```shell
srgan train --config results/train/srgan-x4/RUN/config.yaml --resume results/train/srgan-x4/RUN/last.pt
srgan evaluate --config configs/srgan-x4.yaml --weights results/train/srgan-x4/RUN/best.pt --lpips
```

The checkpoint takes priority over `model.initial_weights`. You may change the total epochs, logging
interval, worker count and reporting benchmarks. Keep the same worker count for the same crop sequence.
Resume checks the training source, shard hashes, holdout filenames and training settings. If you supplied
a custom feature extractor, pass it again with the same module representation and weights.

## Evaluation protocol

The [Set5 and Set14 table](../README.md#set5-and-set14-results) records the published v1.0.0 generators.
For a new run, pass its exported weights explicitly. Evaluate one model at a time on a machine with
enough memory for full-image inference. The prediction command has a separate tiled mode.

1. Run one FP32 forward pass per full LR image in evaluation mode, without tiling or self-ensemble. Use the matching GT crop for each scale.
2. Remove 2, 4 or 8 pixels from each edge of both output and target, according to scale. Convert both images to BT.601 luminance.
3. Compute PSNR on normalized floating-point Y values with an MSE offset of 1e-8. For SSIM, round Y to 8-bit intensities
   and use a valid 11 × 11 Gaussian window with sigma 1.5. Compute the local moments in float64 to preserve precision on flat patches.
4. Average each metric over the 5 or 14 images separately. Round only the final means to two decimals for PSNR and four for SSIM.

Optional `--lpips` uses LPIPS v0.1 with the SqueezeNet backbone on the full RGB images scaled to
[-1, 1]. It uses neither the luminance transform nor the border crop. Saved images use rounded
8-bit RGB, so recomputing floating-point scores from those files can give different results.

After `srgan download all`, the following example reports the benchmark measurements one model at a time.

```python
from srgan import evaluate, load_config

for scale in (2, 4, 8):
    for model in ("srresnet", "srgan"):
        config = load_config(f"configs/{model}-x{scale}.yaml")
        scores = evaluate(config)
        for dataset, values in scores["datasets"].items():
            print(config.name, dataset, f"{values['psnr']:.2f} dB", f"{values['ssim']:.4f}")
```

The Python return value and CLI JSON contain `datasets` for the individual results and `mean` for the equal-weight averages.
With `--output results/evaluation/srgan-x4`, predictions go into separate `Set5/` and `Set14/` directories under that path.
