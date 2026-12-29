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
import csv
import random
from collections.abc import Callable
from concurrent.futures import Executor, Future
from copy import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from shutil import copyfile
from typing import Any

import torch
import torch.distributed as dist

from srgan.models.networks import Discriminator, Generator

from .files import stage_output_file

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


def _save_payload(path: Path, payload: dict, *, copies: tuple[Path, ...] = ()) -> None:
    """Publish a complete file only after serialization succeeds.

    Args:
        path (Path): Destination file.
        payload (dict): Tensors and primitive metadata.
        copies: Additional destinations for identical bytes.
    """
    with stage_output_file(path) as temporary:
        torch.save(payload, temporary)
    for destination in copies:
        with stage_output_file(destination) as temporary:
            copyfile(path, temporary)


@dataclass
class TrainingRecords:
    """Keep the committed metric rows and best generator snapshots together.

    Attributes:
        rows: One immutable row per completed epoch.
        best: Portable CPU weights indexed by the metric that selected them.
    """

    rows: list[dict] = field(default_factory=list)
    best: dict[str, dict] = field(default_factory=dict)

    def publish(self, run: Path, selection: str, improved: list[str] | None = None) -> None:
        """Publish derived files after committing last.pt, or rebuild them on resume.

        Args:
            run: Experiment directory.
            selection: Metric selecting best.pt.
            improved: Newly improved metrics. Omit to restore every best file and the entire CSV.
        """
        for metric in self.best if improved is None else improved:
            copies = (Path(run, "best.pt"),) if selection == metric else ()
            _save_payload(Path(run, f"best_{metric}.pt"), self.best[metric], copies=copies)
        if self.rows:
            path = Path(run, "metrics.csv")
            if improved is None or len(self.rows) == 1:
                with stage_output_file(path) as temporary, temporary.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
                    writer.writeheader()
                    writer.writerows(self.rows)
            else:
                with path.open("a", newline="", encoding="utf-8") as handle:
                    csv.DictWriter(handle, fieldnames=list(self.rows[0])).writerow(self.rows[-1])


def _model_weights(model: Generator | Discriminator, parameters: dict) -> dict:
    """Describe the network associated with a live or averaged parameter snapshot.

    Args:
        model: Network providing the role and constructor arguments.
        parameters: Parameters and buffers to export.

    Returns:
        Standalone weights shared by final and best exports.
    """
    kind = "generator" if isinstance(model, Generator) else "discriminator"
    return {"kind": kind, "architecture": model.architecture, "parameters": parameters}


def save_weights(path: Path, model: Generator | Discriminator, *, copies: tuple[Path, ...] = ()) -> None:
    """Export a standalone network with its constructor parameters.

    Args:
        path (Path): Destination for the portable model.
        model (Generator | Discriminator): Unwrapped generator or discriminator.
        copies (tuple[Path, ...], optional): Additional names for the same serialized weights.
    """
    _save_payload(path, _model_weights(model, model.state_dict()), copies=copies)


def load_weights(path: Path, kind: str = "generator") -> Generator | Discriminator:
    """Build a network from its saved architecture and parameters.

    Args:
        path (Path): Standalone model file.
        kind (str, optional): Required network role. Defaults to ``'generator'``.

    Returns:
        Generator | Discriminator: Strictly loaded CPU network in evaluation mode.

    Raises:
        ValueError: If the network role differs or the model description is incomplete.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or not isinstance(data.get("architecture"), dict) or not isinstance(data.get("parameters"), dict):
        raise ValueError(f"Expected standalone {kind} weights at {path}")
    if kind not in MODELS or data.get("kind") != kind:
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


def _commit_epoch(path: Path, payload: dict, improved: list[str], report: Callable[[dict], None] | None) -> None:
    """Write the recovery point before updating any derived files.

    Args:
        path: Full checkpoint destination.
        payload: Independent CPU snapshot.
        improved: Metrics whose best weights changed in this epoch.
        report: Log the committed row on the writer thread.
    """
    _save_payload(path, payload)
    if payload["rows"]:
        records = TrainingRecords(payload["rows"], payload["best"])
        records.publish(path.parent, payload["settings"]["evaluation"]["selection_metric"], improved)
        if report is not None:
            report(records.rows[-1])


def save_checkpoint(
    path: Path,
    progress: TrainingProgress,
    components: dict,
    settings: dict,
    *,
    executor: Executor,
    records: TrainingRecords | None = None,
    improved: list[str] | None = None,
    report: Callable[[dict], None] | None = None,
) -> Future[None] | None:
    """Collect random streams and publish one consistent epoch snapshot on rank zero.

    Args:
        path (Path): Checkpoint destination.
        progress (TrainingProgress): Epoch, step and validation history.
        components (dict): Unwrapped models, optimizers, schedulers, EMA and gradient scaler.
        settings (dict): Training settings that must agree on resume.
        executor (Executor): Background writer for an independent host snapshot.
        records: Epoch metrics and best snapshots for the current run.
        improved: Metrics whose best weights changed this epoch.
        report: Optional logger for a committed epoch.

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
        "settings": settings,
        "progress": asdict(progress),
        "states": {name: component.state_dict() for name, component in components.items()},
        "rank_rng": streams,
    }
    snapshot = _copy_to_cpu(payload)
    if cuda:
        # Wait once for all nonblocking copies before the writer reads host memory.
        torch.cuda.current_stream().synchronize()
    records = records or TrainingRecords()
    if improved:
        states = snapshot["states"]
        parameters = states["generator"]
        if "ema" in states:
            parameters = {key.removeprefix("module."): value for key, value in states["ema"].items() if key.startswith("module.")}
        weights = _model_weights(components["generator"], parameters)
        records.best.update(dict.fromkeys(improved, weights))
    # Rows and CPU tensors are immutable after capture. Only the containers need copying.
    snapshot["rows"] = records.rows.copy()
    snapshot["best"] = records.best.copy()
    return executor.submit(_commit_epoch, path, snapshot, improved or [], report)


def load_checkpoint(path: Path, components: dict, settings: dict, *, records: TrainingRecords | None = None) -> TrainingProgress:
    """Restore all components and random streams together.

    Args:
        path (Path): Full training checkpoint.
        components (dict): Objects to update in place.
        settings (dict): Expected training settings.
        records: Destination for the committed history and best generators on rank zero.

    Returns:
        TrainingProgress: State at the last completed epoch.

    Raises:
        ValueError: If the training state is incomplete or the settings or component names differ.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(data, dict)
        or data.get("settings") != settings
        or not isinstance(data.get("progress"), dict)
        or not isinstance(data.get("states"), dict)
        or data["states"].keys() != components.keys()
        or not isinstance(data.get("rank_rng"), list)
        or len(data["rank_rng"]) != settings["world_size"]
        or not isinstance(data.get("rows"), list)
        or not isinstance(data.get("best"), dict)
    ):
        raise ValueError(f"Checkpoint does not match the training configuration: {path}")
    progress = TrainingProgress(**data["progress"])
    for name, component in components.items():
        component.load_state_dict(data["states"][name])
    rank = dist.get_rank() if settings["world_size"] > 1 else 0
    if records is not None and rank == 0:
        records.rows = data["rows"]
        records.best = data["best"]
    rng = data["rank_rng"][rank]
    random.setstate(rng["python"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None:
        torch.cuda.set_rng_state(rng["cuda"])
    return progress
