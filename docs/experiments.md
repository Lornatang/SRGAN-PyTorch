# Running experiments

All relative paths resolve from your working directory. Each recipe in [configs](../configs) works for training and evaluation.
The [Config definition](../srgan/config.py) contains the complete field list and defaults.

## Inputs

The [ImageNet subset][imagenet] supplies the training originals. The [benchmark collection][benchmarks] contains one ZIP per dataset.
For validation with the supplied recipes, download Set5 and Set14. Training also requires ImageNet.
You can download the archives from the links above or use the Hugging Face CLI from the project root.

```shell
hf download ChangyuLiu/ImageNet ImageNet.zip SHA256SUMS images.sha256 --repo-type dataset --local-dir downloads/train
hf download ChangyuLiu/sr-benchmarks Set5.zip Set14.zip SHA256SUMS --repo-type dataset --local-dir downloads/benchmarks
```

Check each ZIP against the `SHA256SUMS` file in its download folder. On Windows, use `Get-FileHash -Algorithm SHA256`.
On Linux, use `sha256sum`. The [training manifest][train-sums] also covers [images.sha256][images], which lists every original JPEG.
The [benchmark manifest][benchmark-sums] covers all ten archives.

Extract each ZIP directly into `datasets/`. The archives already contain their top-level folders.

```shell
python -m zipfile -e downloads/train/ImageNet.zip datasets
python -m zipfile -e downloads/benchmarks/Set5.zip datasets
python -m zipfile -e downloads/benchmarks/Set14.zip datasets
```

Keep the dataset names as shown and use lowercase directory names inside each benchmark. The 4× recipes use this layout.

```text
datasets/
  ImageNet/
    ILSVRC2012_val_00000002.JPEG
    ILSVRC2012_val_00000027.JPEG
    ...
  Set5/
    original/bird.png
    x4/
      gt/bird.png
      lr/bird.png
  Set14/
    original/baboon.png
    x4/
      gt/baboon.png
      lr/baboon.png
```

### Training originals

The training archive contains 4,891 full-resolution RGB JPEGs from the ILSVRC 2012 classification validation split.
This project uses them as training inputs for super-resolution. Place at least `batch_size` images directly in `train_dir`.
The default is `datasets/ImageNet/`.
Image dimensions can vary and need not be divisible by the scale. Each time the loader reads an image, it performs these steps.

1. Extend the right or bottom edge by repeating the last pixel column or row if that side is shorter than `patch_size`.
2. Sample one random square of side `patch_size`, rotate it by a random multiple of 90° and optionally flip it horizontally.
3. Apply antialiased bicubic downsampling and clip the result to `[0, 1]` after both filter passes. The default 96 × 96 target produces
   a 48 × 48, 24 × 24 or 12 × 12 input at 2×, 4× or 8× respectively.

The loader leaves the original files untouched. Only the patch size must be divisible by the scale.

### Evaluation pairs

| Dataset | Images per scale | Available scale folders |
| --- | ---: | --- |
| Set5 | 5 | `x2`, `x3`, `x4`, `x8` |
| Set14 | 14 | `x2`, `x3`, `x4`, `x8` |
| BSDS100 | 100 | `x2`, `x3`, `x4`, `x8` |
| Urban100 | 100 | `x2`, `x3`, `x4`, `x8`, `x16` |
| Manga109 | 109 | `x2`, `x3`, `x4`, `x8`, `x16` |
| General-100 | 100 | `x2`, `x3`, `x4`, `x8` |
| BSD-200 | 200 | `x2`, `x3`, `x4`, `x8`, `x16` |
| SunHays80 | 80 | `x2`, `x3`, `x4`, `x8`, `x16` |

List one or more dataset roots under `validation_dirs`. Each root must have a unique directory name.
Training and standalone evaluation both select the `x<scale>` folder for the model's scale of 2×, 4× or 8×.

```yaml
scale: 4
train_dir: datasets/ImageNet
validation_dirs:
  - datasets/Set5
  - datasets/Set14
```

For a single validation set, use `validation_dirs: [datasets/Set5]`. To compare more sets, add one root per line.
Evaluation reads only the selected folder's `lr/` and `gt/` files. Both directories must have identical image names,
and each target must be `scale` times as wide and as tall as its input. Keep the matching target for each scale,
since different scales may use different crops of the original.

The eight paired archives keep the supplied bicubic (BIC) inputs. An independent numerical check against MATLAB-style
antialiased bicubic downsampling found a maximum difference of one level per 8-bit channel across all 3,321 pairs.
Evaluation uses the stored pixels without resampling. The `original/` folders and additional scales are available for reference.

Two additional archives support visual comparison. `RealSRSet/original/` contains 20 inputs and `RealSR_JPEG/original/`
contains their 4× super-resolution outputs. Neither provides ground truth. Exclude both from `validation_dirs`.

### Checkpoint selection

At the end of each epoch, average the per-image PSNR and SSIM within each dataset. Then average those means with equal weight
for every dataset. With the default configuration, the selection score is `(PSNR_Set5 + PSNR_Set14) / 2`.
Set5 and Set14 each contribute 50% even though they contain different numbers of images.

Training replaces `best.pt` only when the unrounded mean PSNR increases. It tracks the highest mean SSIM separately.
Use a dataset outside `validation_dirs` for held-out reporting when the listed datasets guide model selection.

## Recipes

| Option | Behavior |
| --- | --- |
| `stage` | `srresnet` optimizes pixel MSE. `srgan` adds VGG19 feature MSE and an adversarial loss. |
| `scale`, `channels`, `blocks` | Generator architecture. Released models have 64 channels and 16 residual blocks. |
| `initial_weights` | Optional generator file for a fresh run. SRGAN recipes use the corresponding SRResNet generator. |
| `patch_size` | Training target crop. The discriminator requires 96 pixels on each side. |
| `workers`, `batch_size` | For debugging, set workers to zero. Reduce the batch size if memory is limited. |
| `learning_rate`, `adam_eps` | Adam parameters. The supplied 4× recipes use 1e-8 for epsilon, while 2× and 8× use 1e-4. |
| `lr_milestones`, `lr_gamma` | Multiply the learning rate at the listed epochs. An empty list keeps it constant. |
| `pixel_weight`, `content_weight`, `adversarial_weight` | Generator objective coefficients. VGG19 features end at conv5_4 before ReLU. |
| `ema_decay` | Exponential moving average decay. Set to null to disable EMA. Validation uses the live generator. |
| `amp`, `compile` | CUDA mixed precision and optional PyTorch compilation. Compilation defaults to off. |
| `seed`, `log_interval` | Random seed and batch logging interval. |

## Artifacts

Each invocation of `srgan train` starts a separate run unless you supply `--resume`.

```text
results/
  pretrained_models/                 downloaded model files
  train/
    srgan-x4/
      <timestamp>/
        config.yaml                  effective configuration
        environment.json             interpreter, GPU, libraries and Git revision when available
        metrics.csv                  per-dataset scores, means and running maxima
        tensorboard/                 training losses and validation metrics
        best.pt                      generator with the highest mean validation PSNR
        generator.pt                 last generator
        discriminator.pt             last discriminator, for SRGAN
        last.pt                      full state for the next epoch
```

The console, `metrics.csv` and TensorBoard report individual and mean scores. In the CSV, `psnr` and `ssim` are the means.
For example, `Set5/psnr` and `Set14/psnr` hold the individual dataset scores.
Run `tensorboard --logdir results/train` to compare `validation/Set5/psnr`, `validation/Set14/psnr` and `validation/psnr`.

The portable format `srgan.weights.v1` stores the network role, architecture and parameters.
Use `srgan.utils.checkpoint.load_weights(path, "discriminator")` to load a discriminator.
Use a generator for evaluation and prediction.

The full format `srgan.training.v1` stores the component states, optimizer settings, progress, RNG states and validation maxima together.
SRGAN stores both networks in the same snapshot. The snapshot also contains the EMA, scaler and schedulers when enabled.
Each file is written through a temporary file on the same volume and replaced after the write completes.

## Resume

Training updates `last.pt` after each completed validation. If you stop partway through an epoch,
resuming repeats that epoch from the beginning. Wait for the first `last.pt` before stopping.
Copy it to a separate file if you want to keep a particular epoch.

Replace `RUN` with the timestamp of your experiment. Use its saved `config.yaml` to continue in the same directory.
Set `epochs` to the total target. For example, to train five more epochs after completing ten, set `epochs: 15`.

```shell
srgan train --config results/train/srgan-x4/RUN/config.yaml --resume results/train/srgan-x4/RUN/last.pt
srgan evaluate --config configs/srgan-x4.yaml --weights results/train/srgan-x4/RUN/best.pt
```

The supplied checkpoint takes priority over `initial_weights`. You can change the total epochs, worker count and logging interval.
Keep the worker count and dataset unchanged to reproduce the same sequence of random crops.
Other settings, including the ordered list of validation roots, must match the saved training configuration.
For a new objective or dataset, start a fresh run with `initial_weights`.

## Evaluation protocol

The [Set5 and Set14 results](../README.md#set5-and-set14-results) use all six v1.0.0 generators and fixed pairs at 2×, 4× and 8×.
The original and repackaged archives contain the same image bytes. Changes to the paths and ZIP metadata give them different SHA-256 digests.

| Dataset | Archive layout | SHA-256 |
| --- | --- | --- |
| Set5 | Original | `b72c22fe38f98c3379e243c8b4f429c4a38a7c3d85a63e097d42db86b3066951` |
| Set5 | Lowercase folders | `25ee72819427643009e9d8a7e62b18694dd1c5b22a502a4fad187e12b69e782f` |
| Set14 | Original | `8164f23b07020671840ec94fb6bb43c8f364c08983f29d1f45cf2059a317e6dd` |
| Set14 | Lowercase folders | `8a1f8abfb8febd0b94bc35142b0cacecb43dbd5b1af05a30d1131981926d7fdd` |

1. Run one FP32 forward pass per full LR image in evaluation mode, without tiling or self-ensemble. Use the matching GT crop for each scale.
2. Remove 2, 4 or 8 pixels from each edge of both output and target, according to scale. Convert both images to BT.601 luminance.
3. Compute PSNR on normalized floating-point Y values with an MSE offset of 1e-8. For SSIM, round Y to 8-bit intensities
   and use a valid 11 × 11 Gaussian window with sigma 1.5. Compute the local moments in float64 to preserve precision on flat patches.
4. Average each metric over the 5 or 14 images separately. Round only the final means to two decimals for PSNR and four for SSIM.

Run `srgan download all` once. From the project root, the following example reproduces all 12 measurements without editing the recipes.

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

[imagenet]: https://huggingface.co/datasets/ChangyuLiu/ImageNet
[benchmarks]: https://huggingface.co/datasets/ChangyuLiu/sr-benchmarks
[train-sums]: https://huggingface.co/datasets/ChangyuLiu/ImageNet/resolve/main/SHA256SUMS
[images]: https://huggingface.co/datasets/ChangyuLiu/ImageNet/resolve/main/images.sha256
[benchmark-sums]: https://huggingface.co/datasets/ChangyuLiu/sr-benchmarks/resolve/main/SHA256SUMS
