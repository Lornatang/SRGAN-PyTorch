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
import json
import os
import platform
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from srgan.config import Config
from srgan.metrics.quality import EvaluationResult
from srgan.utils.checkpoint import TrainingProgress
from srgan.utils.files import stage_output_file


@dataclass(frozen=True)
class TrainingContext:
    """Identify one process in a training run.

    Attributes:
        device: Device bound to this process.
        rank: Global process index.
        world_size: Number of processes sharing a training batch.
    """

    device: torch.device
    rank: int = 0
    world_size: int = 1

    @property
    def distributed(self) -> bool:
        """Whether multiple processes share this run.

        Returns:
            bool: True when this run has multiple processes.
        """
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        """Whether this process writes shared experiment files.

        Returns:
            bool: True for the process responsible for shared output.
        """
        return self.rank == 0


def build_epoch_record(progress: TrainingProgress, evaluation: EvaluationResult) -> dict:
    """Flatten progress and per-dataset results into one checkpoint and CSV row.

    Args:
        progress (TrainingProgress): Updated counters and best scores.
        evaluation (EvaluationResult): Per-dataset scores and their equal-weight mean.

    Returns:
        dict: Flat fields for one completed epoch.
    """
    row = asdict(progress)
    for name, scores in evaluation["datasets"].items():
        row.update({f"{name}/{key}": value for key, value in scores.items()})
    return row


def log_epoch_metrics(row: dict, add_scalar: Callable[[str, float, int], None]) -> None:
    """Log committed validation metrics to the console and TensorBoard.

    Args:
        row (dict): Flattened result for one epoch.
        add_scalar (Callable[[str, float, int], None]): TensorBoard scalar writer.
    """
    groups: dict[str, list[str]] = {}
    for key, value in row.items():
        if value is None or ("/" not in key and key not in ("psnr", "ssim", "lpips")):
            continue
        add_scalar(f"validation/{key}", value, row["epoch"])
        name, _, metric = key.rpartition("/")
        groups.setdefault(name or "Mean", []).append(f"{metric} {value:.6f}")
    for name, values in groups.items():
        print(f"Epoch {row['epoch']} {name} {' '.join(values)}")


def resolve_device(name: str) -> torch.device:
    """Resolve automatic selection and validate requested hardware.

    Args:
        name (str): Auto, CPU or a CUDA device string.

    Returns:
        torch.device: A usable PyTorch device.

    Raises:
        ValueError: If the requested device type is unsupported or the CUDA device is unavailable.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"CUDA device unavailable: {name}")
    elif device.type != "cpu":
        raise ValueError(f"Unsupported device: {name}")
    return device


def save_run_metadata(run: Path, config: Config, context: TrainingContext, metadata: dict, backend: str, epoch: int) -> None:
    """Write the resolved recipe, runtime environment and data provenance.

    Args:
        run (Path): Existing directory for the experiment.
        config (Config): Recipe with defaults applied.
        context (TrainingContext): Device and process identity for this run.
        metadata (dict): Training and benchmark sources, revisions, shard hashes and counts.
        backend (str): Training execution backend selected for this device.
        epoch (int): Number of already committed epochs, zero for a new run.
    """
    device = context.device
    environment = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": version("torchvision"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "training_backend": backend,
        "precision": "amp-fp16" if device.type == "cuda" else "fp32",
        "optimizer": "fused Adam" if device.type == "cuda" else "Adam",
        "world_size": context.world_size,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    root = Path(__file__).resolve().parents[2]
    if Path(root, ".git").exists():
        try:
            environment["commit"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                text=True,
                cwd=root,
                env=os.environ.copy(),
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            environment["commit"] = None
    recipe = asdict(config)
    if epoch == 0:
        for name, payload in (("data", metadata), ("environment", environment)):
            with stage_output_file(Path(run, f"{name}.json")) as temporary:
                temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        with stage_output_file(Path(run, "config.yaml")) as temporary:
            temporary.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    event = {"time": datetime.now(UTC).isoformat(), "resume_epoch": epoch, "config": recipe, "environment": environment}
    with Path(run, "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event) + "\n")


@contextmanager
def training_context(name: str) -> Iterator[TrainingContext]:
    """Select a local device and own only process groups started here.

    Args:
        name (str): Requested device. Under torchrun each CUDA process uses LOCAL_RANK.

    Yields:
        TrainingContext: Device and process identity after distributed initialization.

    Raises:
        ValueError: If the requested CUDA index conflicts with the local rank.
    """
    device = resolve_device(name)
    initialized = dist.is_initialized()
    world_size = dist.get_world_size() if initialized else int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and device.type == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else torch.cuda.current_device()
        if device.index is not None and device.index != local_rank:
            raise ValueError("Use --device cuda with torchrun to select the GPU for each local rank")
        device = resolve_device(f"cuda:{local_rank}")
    own_group = world_size > 1 and not initialized
    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with context:
        if own_group:
            dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        try:
            rank = dist.get_rank() if world_size > 1 else 0
            yield TrainingContext(device, rank, world_size)
        finally:
            if own_group:
                dist.destroy_process_group()
