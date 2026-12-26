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
"""Shared validation loop for training and standalone evaluation."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from srgan.config import PRETRAINED_DIR, Config, load_config
from srgan.data import ImageDataset
from srgan.metrics import image_quality
from srgan.utils.checkpoint import load_weights
from srgan.utils.image import to_bgr, write_image
from srgan.utils.runtime import resolve_device


def validation_loader(config: Config) -> DataLoader:
    """Load variable-size validation pairs one at a time.

    Args:
        config: Recipe with data directory and scale.

    Returns:
        A reusable loader in deterministic file order.
    """
    root = Path(config.validation_dir)
    return DataLoader(ImageDataset(root / "GT", config.scale, root / "LR"), batch_size=1)


@torch.inference_mode()
def score(model: nn.Module, loader: DataLoader, config: Config, device: torch.device, output: Path | None = None) -> dict[str, float]:
    """Average PSNR and SSIM over images, independent of batch size.

    Args:
        model: Generator on the selected device.
        loader: Paired inputs and targets.
        config: Crop and color settings.
        device: Evaluation device.
        output: Optional directory for reconstructed images.

    Returns:
        Mean PSNR and SSIM.
    """
    model.eval()
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    count = 0
    for batch in loader:
        sr = model(batch["lr"].to(device))
        scores = image_quality(sr, batch["gt"].to(device), config.scale, config.y_only)
        totals += torch.stack(scores).sum(dim=1)
        count += len(sr)
        if output:
            for name, image in zip(batch["name"], sr, strict=True):
                write_image(output / name, to_bgr(image))
    psnr, ssim = (totals / count).tolist()
    return {"psnr": psnr, "ssim": ssim}


def evaluate(
    config: Config | str | Path, weights: str | Path | None = None, device: str = "auto", output: str | Path | None = None
) -> dict[str, float]:
    """Evaluate a standalone generator against a paired dataset.

    Args:
        config: Recipe object or YAML path.
        weights: Model path, defaulting to the published recipe weights.
        device: Auto, CPU or a CUDA device.
        output: Optional directory for the predictions.

    Returns:
        Mean per-image PSNR and SSIM.
    """
    recipe = load_config(config)
    target = resolve_device(device)
    model = load_weights(Path(weights) if weights else PRETRAINED_DIR / f"{recipe.name}.pt")
    if model.architecture["scale"] != recipe.scale:
        raise ValueError("Generator and evaluation scale differ")
    return score(model.to(target), validation_loader(recipe), recipe, target, Path(output) if output else None)
