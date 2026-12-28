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
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from srgan.models import Discriminator, Generator

from .files import atomic_output


@dataclass
class Progress:
    """Track completed epochs, optimizer iterations and validation extrema."""

    epoch: int = 0
    step: int = 0
    psnr: float = 0.0
    ssim: float = 0.0
    best_psnr: float = float("-inf")
    best_ssim: float = float("-inf")

    def record(self, psnr: float, ssim: float) -> bool:
        """Finish an epoch and track the two metrics independently.

        Args:
            psnr (float): Mean validation PSNR in decibels.
            ssim (float): Mean validation SSIM.

        Returns:
            bool: Whether PSNR improved enough to replace the selected model.
        """
        improved = psnr > self.best_psnr
        self.epoch += 1
        self.psnr, self.ssim = psnr, ssim
        self.best_psnr = max(psnr, self.best_psnr)
        self.best_ssim = max(ssim, self.best_ssim)
        return improved


def _save(path: Path, payload: dict) -> None:
    """Publish a complete file only after serialization succeeds.

    Args:
        path (Path): Destination file.
        payload (dict): Tensors and primitive metadata.
    """
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)


def save_weights(path: Path, model: Generator | Discriminator) -> None:
    """Export a standalone network with its constructor parameters.

    Args:
        path (Path): Destination for the portable model.
        model (Generator | Discriminator): Unwrapped generator or discriminator.
    """
    kind = "generator" if isinstance(model, Generator) else "discriminator"
    _save(path, {"format": "srgan.weights.v1", "kind": kind, "architecture": model.architecture, "parameters": model.state_dict()})


def load_weights(path: Path, kind: str = "generator") -> Generator | Discriminator:
    """Build a network from its saved architecture and parameters.

    Args:
        path (Path): Standalone model file.
        kind (str, optional): Required network role. Defaults to ``'generator'``.

    Returns:
        Generator | Discriminator: Strictly loaded CPU network in evaluation mode.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "srgan.weights.v1" or data.get("kind") != kind:
        raise ValueError(f"Expected {kind} weights at {path}, got {data.get('kind')}")
    factory = Generator if kind == "generator" else Discriminator
    model = factory(**data["architecture"])
    model.load_state_dict(data["parameters"])
    return model.eval()


def save_checkpoint(path: Path, progress: Progress, components: dict, settings: dict) -> None:
    """Persist one consistent snapshot at an epoch boundary.

    Args:
        path (Path): Checkpoint destination.
        progress (Progress): Epoch, step and validation history.
        components (dict): Named models, optimizers, schedulers, EMA and gradient scaler.
        settings (dict): Training settings that must agree on resume.
    """
    _save(
        path,
        {
            "format": "srgan.training.v1",
            "settings": settings,
            "progress": asdict(progress),
            "states": {name: component.state_dict() for name, component in components.items()},
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        },
    )


def restore_checkpoint(path: Path, components: dict, settings: dict) -> Progress:
    """Restore all components and random streams together.

    Args:
        path (Path): Full training checkpoint.
        components (dict): Objects to update in place.
        settings (dict): Expected training settings.

    Returns:
        Progress: Progress at the last completed epoch.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "srgan.training.v1" or data["settings"] != settings or data["states"].keys() != components.keys():
        raise ValueError(f"Checkpoint does not match the training configuration: {path}")
    for name, component in components.items():
        component.load_state_dict(data["states"][name])
    random.setstate(data["python_rng"])
    torch.set_rng_state(data["torch_rng"])
    if data["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(data["cuda_rng"][: torch.cuda.device_count()])
    return Progress(**data["progress"])
