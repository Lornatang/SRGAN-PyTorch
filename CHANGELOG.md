# Changelog

## Unreleased

- Stabilized SSIM on flat patches and refreshed the Set5 and Set14 measurements.
- Clipped bicubic training inputs to the RGB range and kept discriminator BatchNorm statistics fixed during generator updates.
- Linked the ImageNet training subset and super-resolution benchmarks on Hugging Face with download and extraction instructions.
- Added multi-dataset validation and selected `best.pt` by the equally weighted mean of per-dataset PSNR scores.
- Standardized benchmark paths as `datasets/<name>/x<scale>/{gt,lr}` and evaluated all six released generators on Set5 and Set14.
- Added per-image random crops, augmentation and bicubic downsampling for training on full-resolution images of varying sizes.
- Consolidated training, validation and inference into the `srgan` package and CLI.
- Added six YAML recipes and a single training loop for SRResNet and SRGAN.
- Separated inference models from resumable training snapshots and recorded metrics and environment metadata per run.
- Added checksum-verified model downloads and CPU tests.
- Centralized dependencies and tooling in `pyproject.toml`.
- Limited Python support to 3.12 and 3.13, with 3.13 recommended.

## Model assets v1.0.0

- Published nine standalone networks for 2×, 4× and 8× super-resolution and their SHA-256 checksums.
