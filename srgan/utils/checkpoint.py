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
import hashlib
import random
from concurrent.futures import Executor, Future
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from srgan.models import Discriminator, Generator

from .files import atomic_output


@dataclass
class Progress:
    """Track training progress and validation scores across checkpoints.

    Attributes:
        epoch (int): Number of completed epochs.
        step (int): Number of training batches processed.
        generator_updates (int): Number of successful generator optimizer steps.
        discriminator_updates (int): Number of successful discriminator optimizer steps.
        lpips (float | None): Latest validation LPIPS, or None when disabled.
        best_lpips (float): Lowest recorded LPIPS, or infinity before the first measurement.
        psnr (float): Latest validation PSNR in decibels.
        ssim (float): Latest validation SSIM.
        best_psnr (float): Highest recorded PSNR in decibels.
        best_ssim (float): Highest recorded SSIM.
    """

    epoch: int = 0
    step: int = 0
    generator_updates: int = 0
    discriminator_updates: int = 0
    lpips: float | None = None
    best_lpips: float = float("inf")
    psnr: float = 0.0
    ssim: float = 0.0
    best_psnr: float = float("-inf")
    best_ssim: float = float("-inf")

    def record(self, psnr: float, ssim: float, lpips: float | None = None) -> bool:
        """Complete an epoch and update each metric's best score independently.

        Args:
            psnr (float): Mean validation PSNR in decibels.
            ssim (float): Mean validation SSIM.
            lpips (float | None, optional): Mean validation LPIPS, or None to skip it.

        Returns:
            bool: True if PSNR strictly exceeded its previous best.
        """
        improved = psnr > self.best_psnr
        self.epoch += 1
        self.psnr, self.ssim, self.lpips = psnr, ssim, lpips
        self.best_psnr = max(psnr, self.best_psnr)
        self.best_ssim = max(ssim, self.best_ssim)
        if lpips is not None:
            self.best_lpips = min(lpips, self.best_lpips)
        return improved


def feature_identity(features: nn.Module) -> str:
    """Fingerprint the frozen feature extractor for resume checks.

    Args:
        features (nn.Module): Feature extractor used to compute content loss.

    Returns:
        str: SHA-256 digest of the module representation and named state tensors in hexadecimal.
    """
    digest = hashlib.sha256(repr(features).encode())
    for name, value in features.state_dict().items():
        digest.update(f"{name} {value.dtype} {value.shape}".encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def _save(path: Path, payload: dict) -> None:
    """Publish a complete file only after serialization succeeds.

    Args:
        path (Path): Destination file.
        payload (dict): Tensors and primitive metadata.
    """
    with atomic_output(path) as temporary:
        torch.save(payload, temporary)


def save_weights(path: Path, model: Generator | Discriminator, *, copies: tuple[Path, ...] = ()) -> None:
    """Export a standalone network with its constructor parameters.

    Args:
        path (Path): Destination for the portable model.
        model (Generator | Discriminator): Unwrapped generator or discriminator.
        copies (tuple[Path, ...], optional): Additional names for the same serialized weights.
    """
    kind = "generator" if isinstance(model, Generator) else "discriminator"
    _save(path, {"format": "srgan.weights.v1", "kind": kind, "architecture": model.architecture, "parameters": model.state_dict()})
    for destination in copies:
        with atomic_output(destination) as temporary:
            copyfile(path, temporary)


def load_weights(path: Path, kind: str = "generator") -> Generator | Discriminator:
    """Build a network from its saved architecture and parameters.

    Args:
        path (Path): Standalone model file.
        kind (str, optional): Required network role. Defaults to ``'generator'``.

    Returns:
        Generator | Discriminator: Strictly loaded CPU network in evaluation mode.

    Raises:
        ValueError: If the file format or saved network role does not match the request.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "srgan.weights.v1" or data.get("kind") != kind:
        raise ValueError(f"Expected {kind} weights at {path}, got {data.get('kind')}")
    factory = Generator if kind == "generator" else Discriminator
    model = factory(**data["architecture"])
    model.load_state_dict(data["parameters"])
    return model.eval()


def _cpu_snapshot(value: Any) -> Any:
    """Detach a checkpoint tree from live parameters and optimizer buffers.

    Args:
        value (Any): Nested state dictionaries, sequences, tensors or scalar metadata.

    Returns:
        Any: Independent host storage. Wait for queued CUDA copies before reading it.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True, non_blocking=True)
    if isinstance(value, dict):
        result = copy(value)
        for key, item in value.items():
            result[key] = _cpu_snapshot(item)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu_snapshot(item) for item in value)
    return value


def save_checkpoint(path: Path, progress: Progress, components: dict, settings: dict, *, executor: Executor | None = None) -> Future[None] | None:
    """Collect random streams and publish one consistent epoch snapshot on rank zero.

    Args:
        path (Path): Checkpoint destination.
        progress (Progress): Epoch, step and validation history.
        components (dict): Unwrapped models, optimizers, schedulers, EMA and gradient scaler.
        settings (dict): Training settings that must agree on resume.
        executor (Executor | None, optional): Background writer. Omit for synchronous saves.

    Returns:
        Future[None] | None: Pending write on the primary rank, or None for other ranks
            and synchronous writes.
    """
    cuda = settings.get("device_type") == "cuda"
    rng = {"python": random.getstate(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if cuda else None}
    world_size = settings.get("world_size", 1)
    streams: list[Any] | None = [rng]
    if world_size > 1:
        streams = [None] * world_size if dist.get_rank() == 0 else None
        dist.gather_object(rng, streams, dst=0)
        if streams is None:
            return None
    payload = {
        "format": "srgan.training.v3",
        "settings": settings,
        "progress": asdict(progress),
        "states": {name: component.state_dict() for name, component in components.items()},
        "rank_rng": streams,
    }
    if executor is not None:
        snapshot = _cpu_snapshot(payload)
        if torch.cuda.is_initialized():
            # Wait once for all nonblocking tensor copies before the writer reads host memory.
            torch.cuda.current_stream().synchronize()
        return executor.submit(_save, path, snapshot)
    _save(path, payload)
    return None


def restore_checkpoint(path: Path, components: dict, settings: dict) -> Progress:
    """Restore all components and random streams together.

    Args:
        path (Path): Full training checkpoint.
        components (dict): Objects to update in place.
        settings (dict): Expected training settings.

    Returns:
        Progress: Progress at the last completed epoch.

    Raises:
        ValueError: If the checkpoint format, training settings or component names differ.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != "srgan.training.v3" or data["settings"] != settings or data["states"].keys() != components.keys():
        raise ValueError(f"Checkpoint does not match the training configuration: {path}")
    for name, component in components.items():
        component.load_state_dict(data["states"][name])
    rank = dist.get_rank() if settings.get("world_size", 1) > 1 else 0
    rng = data["rank_rng"][rank]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    return Progress(**data["progress"])
