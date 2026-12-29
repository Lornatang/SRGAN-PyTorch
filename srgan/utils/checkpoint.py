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
from concurrent.futures import Executor, Future
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import copyfile
from typing import Any

import torch
import torch.distributed as dist

from srgan.models.networks import Discriminator, Generator

from .files import stage_output_file

WEIGHTS_FORMAT = "srgan.weights.v1"
TRAINING_FORMAT = "srgan.training.v3"
MODELS: dict[str, type[Generator] | type[Discriminator]] = {"generator": Generator, "discriminator": Discriminator}


@dataclass
class TrainingProgress:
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

    def finish_epoch(self, psnr: float, ssim: float, lpips: float | None = None) -> list[str]:
        """Complete an epoch and update each metric's best score independently.

        Args:
            psnr (float): Mean validation PSNR in decibels.
            ssim (float): Mean validation SSIM.
            lpips (float | None, optional): Mean validation LPIPS, or None to skip it.

        Returns:
            list[str]: Selection metrics whose best weights should be updated.
        """
        self.epoch += 1
        self.psnr, self.ssim, self.lpips = psnr, ssim, lpips
        self.best_ssim = max(ssim, self.best_ssim)
        improved = []
        if psnr > self.best_psnr:
            self.best_psnr = psnr
            improved.append("psnr")
        if lpips is not None and lpips < self.best_lpips:
            self.best_lpips = lpips
            improved.append("lpips")
        return improved


def _save_payload(path: Path, payload: dict) -> None:
    """Publish a complete file only after serialization succeeds.

    Args:
        path (Path): Destination file.
        payload (dict): Tensors and primitive metadata.
    """
    with stage_output_file(path) as temporary:
        torch.save(payload, temporary)


def save_weights(path: Path, model: Generator | Discriminator, *, copies: tuple[Path, ...] = ()) -> None:
    """Export a standalone network with its constructor parameters.

    Args:
        path (Path): Destination for the portable model.
        model (Generator | Discriminator): Unwrapped generator or discriminator.
        copies (tuple[Path, ...], optional): Additional names for the same serialized weights.
    """
    kind = "generator" if isinstance(model, Generator) else "discriminator"
    _save_payload(path, {"format": WEIGHTS_FORMAT, "kind": kind, "architecture": model.architecture, "parameters": model.state_dict()})
    for destination in copies:
        with stage_output_file(destination) as temporary:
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
    if kind not in MODELS or data.get("format") != WEIGHTS_FORMAT or data.get("kind") != kind:
        raise ValueError(f"Expected {kind} weights at {path}, got {data.get('kind')}")
    model = MODELS[kind](**data["architecture"])
    model.load_state_dict(data["parameters"])
    return model.eval()


def _copy_to_cpu(value: Any) -> Any:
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
            result[key] = _copy_to_cpu(item)
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(_copy_to_cpu(item) for item in value)
    return value


def save_checkpoint(path: Path, progress: TrainingProgress, components: dict, settings: dict, *, executor: Executor) -> Future[None] | None:
    """Collect random streams and publish one consistent epoch snapshot on rank zero.

    Args:
        path (Path): Checkpoint destination.
        progress (TrainingProgress): Epoch, step and validation history.
        components (dict): Unwrapped models, optimizers, schedulers, EMA and gradient scaler.
        settings (dict): Training settings that must agree on resume.
        executor (Executor): Background writer for an independent host snapshot.

    Returns:
        Future[None] | None: Pending write on the primary rank, or None on other ranks.
    """
    cuda = settings["device_type"] == "cuda"
    rng = {"python": random.getstate(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if cuda else None}
    world_size = settings["world_size"]
    streams: list[Any] | None = [rng]
    if world_size > 1:
        streams = [None] * world_size if dist.get_rank() == 0 else None
        dist.gather_object(rng, streams, dst=0)
        if streams is None:
            return None
    payload = {
        "format": TRAINING_FORMAT,
        "settings": settings,
        "progress": asdict(progress),
        "states": {name: component.state_dict() for name, component in components.items()},
        "rank_rng": streams,
    }
    snapshot = _copy_to_cpu(payload)
    if cuda:
        # Wait once for all nonblocking copies before the writer reads host memory.
        torch.cuda.current_stream().synchronize()
    return executor.submit(_save_payload, path, snapshot)


def load_checkpoint(path: Path, components: dict, settings: dict) -> TrainingProgress:
    """Restore all components and random streams together.

    Args:
        path (Path): Full training checkpoint.
        components (dict): Objects to update in place.
        settings (dict): Expected training settings.

    Returns:
        TrainingProgress: State at the last completed epoch.

    Raises:
        ValueError: If the checkpoint format, training settings or component names differ.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data.get("format") != TRAINING_FORMAT
        or data["settings"] != settings
        or data["states"].keys() != components.keys()
        or len(data["rank_rng"]) != settings["world_size"]
    ):
        raise ValueError(f"Checkpoint does not match the training configuration: {path}")
    for name, component in components.items():
        component.load_state_dict(data["states"][name])
    rank = dist.get_rank() if settings["world_size"] > 1 else 0
    rng = data["rank_rng"][rank]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    return TrainingProgress(**data["progress"])
