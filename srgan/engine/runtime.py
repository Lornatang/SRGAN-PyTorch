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
import json
import os
import platform
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from srgan.config import Config
from srgan.metrics.quality import EvaluationResult
from srgan.utils.checkpoint import TrainingProgress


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


@contextmanager
def use_training_device(name: str) -> Iterator[torch.device]:
    """Select a local device and own only process groups started here.

    Args:
        name (str): Requested device. Under torchrun each CUDA process uses LOCAL_RANK.

    Yields:
        torch.device: Device bound to the current training process.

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
            yield device
        finally:
            if own_group:
                dist.destroy_process_group()


def save_run_metadata(run: Path, config: Config, device: torch.device, metadata: dict, backend: str) -> None:
    """Write the resolved recipe, runtime environment and data provenance.

    Args:
        run (Path): Existing directory for the experiment.
        config (Config): Recipe with defaults applied.
        device (torch.device): Resolved training device.
        metadata (dict): Training and benchmark sources, revisions, shard hashes and counts.
        backend (str): Training execution backend selected for this device.
    """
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
        "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    root = Path(__file__).resolve().parents[2]
    if Path(root, ".git").exists():
        try:
            environment["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            environment["commit"] = None
    for name, payload in (("data", metadata), ("environment", environment)):
        Path(run, f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    Path(run, "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")


def log_epoch_metrics(run: Path, progress: TrainingProgress, evaluation: EvaluationResult, add_scalar: Callable[[str, float, int], None]) -> None:
    """Report the same validation scores to the console, TensorBoard and CSV.

    Args:
        run (Path): Experiment directory.
        progress (TrainingProgress): Completed epoch, dataset averages and running best scores.
        evaluation (EvaluationResult): Per-dataset scores and their equally weighted means.
        add_scalar (Callable): Log a metric tag, its value and the completed epoch.
    """
    row = asdict(progress)
    for name, scores in [*evaluation["datasets"].items(), (None, evaluation["mean"])]:
        for metric, value in scores.items():
            key = f"{name}/{metric}" if name else metric
            row[key] = value
            add_scalar(f"validation/{key}", value, progress.epoch)
        values = " ".join(f"{key} {value:.6f}" for key, value in scores.items())
        print(f"Epoch {progress.epoch} {name or 'Mean'} {values}")
    with Path(run, "metrics.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
