# Changelog

## Unreleased

- Check the target epoch before restoring best weights and CSV history. A rejected resume leaves the run directory untouched.
- Validate recipe sections at construction and share the device, rank and process count across training.
- Clip predicted pixels once during conversion to 8-bit BGR images.

- Check the installed wheel in CI and run release regressions for all 18 generator and benchmark combinations.
- Load the SHA-256 verified LPIPS calibration on PyTorch 2.16 and check all seven learned layers.
- Ship six recipes under `srgan/configs/`. Use a short name or a YAML path in the CLI and Python API.
- Specify dataset sources, expected benchmark counts and degradation labels in recipes. Separate generator and discriminator updates.
- Pin PyTorch 2.16.0 and TorchVision 0.29.2. Use the same dependency lock for local development and CI.
- Recover CSV history and best generators from training checkpoints after a failed write. Preserve original run metadata and record each launch.

- Use all 4,891 ImageNet originals for training. Run SRResNet for 3,279 epochs and SRGAN for two 328-epoch phases.
- Switched SRGAN to post-ReLU VGG19 features scaled by 1/12.75 and adversarial loss. Kept RGB in [0, 1] and EMA for validation and export.
- Added `--initial-weights` for fine-tuning an SRResNet export. Fresh SRGAN runs require an initial generator.
- Added `ChangyuLiu/BSD100` and reported PSNR and SSIM for all six v1.0.0 generators.
- Removed random rotations and flips from training crops.
- Standardized internal names without aliases. Use `DatasetSource`, `TrainingConfig`, `BenchmarkDataset`, `TrainingProgress` and `EvaluationResult`.
- Renamed internal helpers to describe their actions, including `build_training_data`, `evaluate_batches`, `compute_psnr_ssim` and `load_checkpoint`.
- Moved implementations to named modules and removed forwarding imports from subpackages. The top-level Python API and CLI remain available.
- Unified Parquet schema checks and cached complete validation batches. Training checkpoints always use the asynchronous checkpoint writer.
- Standardized on numbered Parquet shards in each snapshot's `data/` directory and removed the fixed ImageNet row count.
- Batched bicubic downsampling on the training device and cached equal-size validation pairs on the CPU.
- Enabled CUDA mixed precision, fused Adam, cuDNN tuning and compilation on supported devices. Removed training performance switches.
- Added distributed training with a global batch size, per-rank random states and one writer for asynchronous checkpoints.
- Made prediction precision automatic. CUDA uses FP16 and CPU uses FP32. Removed `--half` and the `half` argument to `Predictor`.
- Reduced repeated work in content normalization, SSIM, loss reporting and best-weight exports.
- Training and evaluation now load pinned Hub or local Parquet snapshots on demand through the Arrow cache, without a separate extraction step.
- Replaced the flat recipes with explicit model, data, training, optimizer, loss and evaluation sections.
- Select checkpoints by averaging the Set5, Set14 and BSD100 scores equally. Resuming requires the same benchmark snapshots.
- Added LPIPS selection for SRGAN, separate best weights per measured selection metric and per-benchmark sample counts.
- Moved clipping out of the generator so pixel loss retains gradients outside the display range.
- Unified the SRResNet and SRGAN updates, skipped disabled networks and recorded successful optimizer updates separately from batches.
- Added configurable prediction batches and tiled prediction. Image exports now round to the nearest 8-bit level.
- Kept standalone model weights and introduced full training checkpoints with dataset, feature extractor, device and process count checks on resume.
- Stabilized SSIM on flat patches and refreshed the Set5 and Set14 measurements.
- Clipped bicubic training inputs to the RGB range and kept discriminator BatchNorm statistics fixed during generator updates.
- Added per-image random crops and bicubic downsampling for training on full-resolution images of varying sizes.
- Consolidated training, validation and inference into the `srgan` package and CLI.
- Added six YAML recipes and a single training loop for SRResNet and SRGAN.
- Separated inference models from resumable training snapshots and recorded metrics and environment metadata per run.
- Added checksum-verified model downloads and CPU tests.
- Centralized dependencies and tooling in `pyproject.toml`.
- Limited Python support to 3.12 and 3.13, with 3.13 recommended.

## Model assets v1.0.0

- Published nine standalone networks for 2×, 4× and 8× super-resolution and their SHA-256 checksums.
