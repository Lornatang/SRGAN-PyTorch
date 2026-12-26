# Changelog

## Unreleased

- Consolidated training, validation and inference into the `srgan` package and CLI.
- Added six YAML recipes and a single training loop for SRResNet and SRGAN.
- Separated inference models from resumable training snapshots and recorded metrics and environment metadata per run.
- Added checksum-verified model downloads, cross-platform image preparation and CPU tests.
- Centralized dependencies and tooling in `pyproject.toml`.
- Limited Python support to 3.12 and 3.13, with 3.13 recommended.

## Model assets v1.0.0

- Published nine standalone networks for 2×, 4× and 8× super-resolution and their SHA-256 checksums.
