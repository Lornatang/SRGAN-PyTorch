# Development

Use **Python 3.13** and pip 25.1 or newer to bootstrap the version of uv declared in
[pyproject.toml](pyproject.toml). Run the following commands from the checkout root.
The project environment lives in `.venv/`. The lockfile covers Python 3.12 and 3.13.

```shell
python -m pip install --group uv
uv sync --locked --python 3.13 --extra train --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy srgan
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

For CUDA 13.2, use `--extra cu132` in place of `--extra cpu`. These mutually exclusive choices
select the PyTorch index in uv. Keep `--no-sync` on subsequent commands to reuse the selected environment.
For other CUDA builds, use the matching official wheel index with pip. Keep torch and torchvision versions
together in `pyproject.toml` and regenerate `uv.lock` with `uv lock` when updating dependencies.

CI installs only the tool groups required by each job. The `dev` group includes those same groups plus pre-commit and pytest-cov.
Ruff, mypy and the package build run in separate Ubuntu jobs on Python 3.13. In parallel, pytest runs
on Ubuntu and Windows with Python 3.12 and 3.13. A new push cancels older runs for the same branch or pull request.

The default suite uses synthetic Parquet snapshots, small networks and an injectable feature extractor.
It uses no public weights or external services. On Linux with Gloo, it also launches a local two-process CPU run.
The fused Adam overflow test runs only when CUDA is available.
The opt-in `tests/test_release.py` suite needs the release weights and benchmark snapshots. Set
`SRGAN_RELEASE_TESTS=1` only on a machine provisioned for full-image inference and run it serially.
Optional Git hooks are available through `pre-commit install`.

## Start a project from this template

Choose **Use this template** on GitHub, create a repository, then clone it. Keep the CLI as a thin adapter
to the same Python API used by notebooks and tests. Start with a single working recipe and model.

1. Rename the Python package and update imports, the distribution name, the training extra, the console
   entry point, package discovery, project URLs and CI commands. Regenerate `uv.lock` with the pinned uv.
2. Replace the architecture, objectives and recipe validation together. Add only the losses and metrics that
   the new task uses. Check output shape, range, gradients and overfitting on one tiny example.
3. Put independent YAML recipes in the package's `configs/` directory. Pin dataset revisions and splits.
   Specify preprocessing, units, expected pair counts, validation and the metric selecting the best weights.
4. Update the weight format identifier, model constructors, CLI defaults, download URL and checksum manifest.
   Ship the new project's own weights and measurements. Adapt the scale matrix and installed-wheel checks
   to the published models. Replace the example images, benchmark table, citation and experiment guide.
5. Verify a clean install outside the checkout. Exercise CLI prediction, training, interruption, resume
   and evaluation with synthetic fixtures, then compare the released generators against recorded scores.

Use the existing modules for shared behavior. Extract a new abstraction when multiple implementations
need it. Keep a model's assumptions next to its recipes, network and tests.

## Code organization

| Module | Responsibility |
| --- | --- |
| `srgan/cli.py` | Command arguments and calls to the Python API |
| `srgan/config.py` | Recipe loading, typed fields and validation |
| `srgan/configs/` | Packaged recipes with pinned data sources and benchmark checks |
| `srgan/data/dataset.py` | Parquet schema checks, partitions, patch sampling and validation batches |
| `srgan/models/networks.py` | Residual blocks, generator and discriminator |
| `srgan/losses/content_loss.py` | Frozen feature extraction and content loss |
| `srgan/metrics/quality.py` | PSNR, SSIM, LPIPS and the evaluation result structure |
| `srgan/engine/` | Training, evaluation, prediction, device selection and experiment records |
| `srgan/utils/checkpoint.py` | Portable weights, training state and asynchronous checkpoint writes |
| `srgan/utils/files.py` | Atomic file writes, release downloads and checksum verification |
| `srgan/utils/image.py` | Image conversion, cropping, bicubic downsampling and image writes |

Keep implementations in named modules. Import internal symbols directly from their defining modules.
The root `srgan/__init__.py` exposes the public API lazily so downloading weights does not import PyTorch.
Setuptools discovers the subdirectories as implicit namespace packages.

Group related code by responsibility within these packages. Reuse common operations and avoid single-use forwarding functions.

## Naming

- Use `PascalCase` nouns for classes. Name configuration sections `*Config` and datasets `*Dataset`.
  Give state and result types a specific subject, such as `TrainingProgress` and `EvaluationResult`.
- Use `snake_case` verbs for functions and methods. Use `build_*` for construction, `compute_*` for metrics and paired
  `load_*` and `save_*` names for persisted data. Name conversions by direction, as in `bgr_to_tensor` and `tensor_to_bgr`.
- Prefix private helpers with a single underscore. Keep Python special methods and PyTorch hooks such as `forward` unchanged.
- Name tests `test_<subject>_<behavior>`. Use nouns for fixtures and `make_*` for test data factories.

Ruff checks class and function naming with [N801](https://docs.astral.sh/ruff/rules/non-camel-case-class-name/)
and [N802](https://docs.astral.sh/ruff/rules/non-lowercase-function-name/).

## Code style

Use `import torch` and write `torch.Tensor` in type hints and docstrings. Import `nn` with `from torch import nn` when needed.
Build filesystem paths with `Path(root, directory, filename)`. Pass each component as a separate argument.
Use Google-style docstrings for classes, functions and methods, including test helpers.
Start with a one-line summary. Add `Args:`, `Returns:` or `Yields:`, `Raises:` and `Attributes:` sections when applicable.
Describe tensor shapes, value ranges and side effects where they matter. Explain algorithm choices in nearby comments.
Begin every Python file with the Larry Apache 2.0 header. Put the first line of code directly below the header.
Omit module and package docstrings. Limit each Python line to 150 characters, including indentation, comments and docstrings.
Declare dependencies in `pyproject.toml`. Add behavioral tests alongside changes.

## Model releases

The [release workflow](.github/workflows/release-tests.yml) runs on manual dispatch, a published release
and the first day of each month at 04:17 UTC. Each scale runs on a separate CPU runner. It verifies
the discriminator, then checks the SRResNet and SRGAN generators on Set5, Set14 and BSD100. The test
tolerances allow 0.006 dB for PSNR and 0.00006 for SSIM against the rounded table.

To run the same checks locally with the active environment, enable `SRGAN_RELEASE_TESTS=1` and execute
`python -m pytest -q tests/test_release.py`. The evaluator uses CUDA when available. Add `-k x4` to verify
one scale. The release files and pinned snapshots download on first use.

The [v1.0.0 release](https://github.com/Lornatang/srgan/releases/tag/v1.0.0) is reserved for pretrained models.
Choose a different tag for the next source release.
When publishing a new weight set, verify tensor shapes, forward outputs and evaluation scores.
Upload the portable models and a SHA-256 manifest. Update the pinned release URL and packaged `srgan/SHA256SUMS` together.
Keep experiment checkpoints, datasets and local model files out of Git.
