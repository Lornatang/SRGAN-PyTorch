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
import platform
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.distributed as dist
import torchvision
import yaml

from srgan.config import Config
from srgan.utils.checkpoint import Progress

from .evaluator import Evaluation


def record_run(run: Path, config: Config, device: torch.device, metadata: dict, backend: str) -> None:
    """Write the resolved recipe, runtime environment and data provenance.

    Args:
        run (Path): Existing directory for the experiment.
        config (Config): Recipe with defaults applied.
        device (torch.device): Resolved training device.
        metadata (dict): Source revision, shard hashes, counts and validation filenames.
        backend (str): Training execution backend selected for this device.
    """
    environment = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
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


def record_epoch(run: Path, progress: Progress, evaluation: Evaluation, add_scalar: Callable[[str, float, int], None]) -> None:
    """Report the same validation scores to the console, TensorBoard and CSV.

    Args:
        run (Path): Experiment directory.
        progress (Progress): Completed epoch, dataset averages and running best scores.
        evaluation (Evaluation): Per-dataset scores and their equally weighted means.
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
