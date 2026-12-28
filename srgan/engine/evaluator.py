# Copyright Larry. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from pathlib import Path
from statistics import fmean
from typing import TypedDict

import torch
from torch import nn
from torch.utils.data import DataLoader

from srgan.config import PRETRAINED_DIR, Config, load_config
from srgan.data import PairedDataset
from srgan.metrics import image_quality
from srgan.utils.checkpoint import load_weights
from srgan.utils.image import to_bgr, write_image
from srgan.utils.runtime import resolve_device


class Evaluation(TypedDict):
    """Report per-dataset scores and their equally weighted means."""

    datasets: dict[str, dict[str, float]]
    mean: dict[str, float]


def validation_loaders(config: Config) -> dict[str, DataLoader]:
    """Load fixed pairs for each dataset at the configured scale.

    Args:
        config (Config): Recipe with the dataset roots and model scale.

    Returns:
        dict[str, DataLoader]: One deterministic loader per dataset name.
    """
    loaders = {}
    for root in map(Path, config.validation_dirs):
        dataset = PairedDataset(Path(root, f"x{config.scale}"), config.scale)
        loaders[root.name] = DataLoader(dataset, batch_size=1)
    return loaders


def _score_dataset(model: nn.Module, loader: DataLoader, config: Config, device: torch.device, output: Path | None) -> dict[str, float]:
    """Average PSNR and SSIM over images, independent of batch size.

    Args:
        model (nn.Module): Generator on the selected device.
        loader (DataLoader): Paired inputs and targets.
        config (Config): Crop and color settings.
        device (torch.device): Evaluation device.
        output (Path | None): Optional directory for reconstructed images.

    Returns:
        dict[str, float]: Mean PSNR and SSIM.
    """
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    count = 0
    for batch in loader:
        lr = batch["lr"].to(device)
        if device.type == "cuda":
            lr = lr.contiguous(memory_format=torch.channels_last)
        sr = model(lr)
        scores = image_quality(sr, batch["gt"].to(device), config.scale, config.y_only)
        totals += torch.stack(scores).sum(dim=1)
        count += len(sr)
        if output:
            for name, image in zip(batch["name"], sr, strict=True):
                write_image(Path(output, name), to_bgr(image))
    psnr, ssim = (totals / count).tolist()
    return {"psnr": psnr, "ssim": ssim}


@torch.inference_mode()
def score(model: nn.Module, loaders: dict[str, DataLoader], config: Config, device: torch.device, output: Path | None = None) -> Evaluation:
    """Evaluate a generator with equal weight for each validation dataset.

    Args:
        model (nn.Module): Generator on the selected device.
        loaders (dict[str, DataLoader]): Fixed image pairs by dataset name.
        config (Config): Crop and color settings.
        device (torch.device): Evaluation device.
        output (Path | None, optional): Optional parent directory for per-dataset predictions. Defaults to ``None``.

    Returns:
        Evaluation: Per-dataset image averages and the mean of each metric across datasets.
    """
    model.eval()
    datasets = {name: _score_dataset(model, loader, config, device, Path(output, name) if output else None) for name, loader in loaders.items()}
    mean = {metric: fmean(scores[metric] for scores in datasets.values()) for metric in ("psnr", "ssim")}
    return {"datasets": datasets, "mean": mean}


def evaluate(config: Config | str | Path, weights: str | Path | None = None, device: str = "auto", output: str | Path | None = None) -> Evaluation:
    """Evaluate a standalone generator on all configured validation datasets.

    Args:
        config (Config | str | Path): Recipe object or YAML path.
        weights (str | Path | None, optional): Model path, defaulting to the published recipe weights. Defaults to ``None``.
        device (str, optional): Auto, CPU or a CUDA device. Defaults to ``'auto'``.
        output (str | Path | None, optional): Optional parent directory for per-dataset predictions. Defaults to ``None``.

    Returns:
        Evaluation: PSNR and SSIM for each dataset and their equally weighted means.
    """
    recipe = load_config(config)
    target = resolve_device(device)
    model = load_weights(Path(weights) if weights else Path(PRETRAINED_DIR, f"{recipe.name}.pt"))
    if model.architecture["scale"] != recipe.scale:
        raise ValueError("Generator and evaluation scale differ")
    if target.type == "cuda":
        model = model.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
    return score(model.to(target), validation_loaders(recipe), recipe, target, Path(output) if output else None)
