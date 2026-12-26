# Running experiments

All relative paths resolve from your working directory. Each recipe in [configs](../configs) works for training and evaluation.
The [Config definition](../srgan/config.py) contains the complete field list and defaults.

## Inputs

- Put training images in a single folder. `python scripts/split_images.py images` writes 128 × 128 PNG patches to a new `data/train` directory.
  The default stride is 64. The last crop touches the far edge. Images smaller than the patch size are skipped.
- Use `--size`, `--stride` and `--output` to customize patch creation. Keep the training images uniform and divisible by the model scale.
- `train_dir` must contain at least one full batch. Training creates low-resolution inputs with a separable antialiased cubic filter.
  Random crop coordinates, rotations and flips are shared between the LR and GT tensors.
- `validation_dir` must contain `LR` and `GT` folders. An input such as `LR/bird.png` needs a matching `GT/bird.png`.
  The target height and width must equal the input dimensions multiplied by `scale`.
- Use a separate validation set for model selection if you need a held-out test score.
  The example recipes use Set5 for both validation and reporting, so these results are descriptive benchmarks.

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
        metrics.csv                  epoch scores and running maxima
        tensorboard/                 training losses and validation metrics
        best.pt                      generator selected by highest PSNR
        generator.pt                 last generator
        discriminator.pt             last discriminator, for SRGAN
        last.pt                      full state for the next epoch
```

Run `tensorboard --logdir results/train` to inspect the experiments.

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
Other settings must match the saved training configuration. For a new objective or dataset, start a fresh run with `initial_weights`.

## Evaluation protocol

1. Use `python scripts/prepare_set5.py` to materialize Set5 once. The script validates three archives from
   [eugenesiow/Set5](https://huggingface.co/datasets/eugenesiow/Set5/tree/main/data) against fixed SHA-256 values.
   For offline use, supply `--archives DIR` containing `Set5_HR.tar.gz`, `Set5_LR_x2.tar.gz` and `Set5_LR_x4.tar.gz`.
2. For 8×, the script crops excess pixels from the bottom and right, applies symmetric bicubic downsampling and rounds to 8-bit values.
3. Run `srgan download all` and evaluate each recipe. Pass `--output results/evaluation/srgan-x4` to also save images.
4. Crop a border equal to the scale. With `y_only: true`, convert RGB to BT.601 luminance.
   PSNR uses normalized intensities and an MSE offset of 1e-8. SSIM uses rounded 8-bit values and a valid 11 × 11 Gaussian window with sigma 1.5.
5. Average per-image PSNR and SSIM over the dataset. Only PSNR selects the best generator. The highest SSIM is tracked independently.
