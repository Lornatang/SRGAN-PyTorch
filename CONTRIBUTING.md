# Development

Use **Python 3.13** for development. CI tests both supported versions, Python 3.12 and 3.13, on Linux and Windows.
Install the development and training extras in an isolated environment.

```shell
python -m pip install -e ".[train,dev]"
ruff check .
ruff format --check .
mypy srgan
python -m pytest -q
python -m build
```

The test suite uses small synthetic images, reduced networks and an injectable feature extractor.
It runs without public weights, training datasets, a GPU or a network connection.
Optional Git hooks are available through `pre-commit install`.

## Code organization

| Module | Responsibility |
| --- | --- |
| `srgan/cli.py` | Command arguments and calls to the Python API |
| `srgan/config.py` | Recipe defaults and validation |
| `srgan/data/` | Paired samples, degradation and aligned transforms |
| `srgan/models/`, `srgan/losses/`, `srgan/metrics/` | Network definitions and tensor operations |
| `srgan/engine/` | Training, evaluation, prediction and experiment records |
| `srgan/utils/` | File writes, image conversion, device selection and snapshots |
| `srgan/download.py` | Release downloads and checksum verification |

Keep functions focused. Reuse shared behavior and document classes and functions with Google-style docstrings.
Begin every Python file with the Larry Apache 2.0 header. Put the first line of code directly below the header.
Omit module docstrings and limit each Python line to 150 characters.
Declare dependencies in `pyproject.toml`. Add behavioral tests alongside changes.

## Model releases

The [v1.0.0 release](https://github.com/Lornatang/SRGAN-PyTorch/releases/tag/v1.0.0) is reserved for pretrained models.
Choose a different tag for the next source release.
When publishing a new weight set, verify tensor shapes, forward outputs and evaluation scores.
Upload the portable models and a SHA-256 manifest. Update the pinned release URL and packaged `srgan/SHA256SUMS` together.
Keep experiment checkpoints, datasets and local model files out of Git.
