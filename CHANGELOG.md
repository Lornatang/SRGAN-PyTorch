# Changelog

## Unreleased

- Training and evaluation now load pinned Hub or local Parquet snapshots on demand through the Arrow cache, without a separate extraction step.
- Replaced the flat recipes with explicit model, data, training, optimizer, loss and evaluation sections.
- Reserved a fixed ImageNet holdout for checkpoint selection. Set5 and Set14 are independent reporting benchmarks.
- Added LPIPS selection for SRGAN, separate best weights per measured selection metric and per-benchmark sample counts.
- Moved clipping out of the generator so pixel loss retains gradients outside the display range.
- Unified the SRResNet and SRGAN updates, skipped disabled networks and recorded successful optimizer updates separately from batches.
- Consolidated related code within the existing packages. Training and validation share one ordered snapshot of the original images.
- Added configurable prediction batches and tiled prediction. Image exports now round to the nearest 8-bit level.
- Kept standalone v1 weights and introduced v2 training checkpoints with data and feature-extractor checks on resume.
- Stabilized SSIM on flat patches and refreshed the Set5 and Set14 measurements.
- Clipped bicubic training inputs to the RGB range and kept discriminator BatchNorm statistics fixed during generator updates.
- Added per-image random crops, augmentation and bicubic downsampling for training on full-resolution images of varying sizes.
- Consolidated training, validation and inference into the `srgan` package and CLI.
- Added six YAML recipes and a single training loop for SRResNet and SRGAN.
- Separated inference models from resumable training snapshots and recorded metrics and environment metadata per run.
- Added checksum-verified model downloads and CPU tests.
- Centralized dependencies and tooling in `pyproject.toml`.
- Limited Python support to 3.12 and 3.13, with 3.13 recommended.

## Model assets v1.0.0

- Published nine standalone networks for 2×, 4× and 8× super-resolution and their SHA-256 checksums.
