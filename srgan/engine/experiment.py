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
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torchvision
import yaml

from srgan.config import Config
from srgan.utils.checkpoint import Progress

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

    from .evaluator import Evaluation


def record_run(run: Path, config: Config, device: torch.device) -> None:
    """Write the effective configuration and runtime metadata.

    Args:
        run (Path): Directory for this experiment.
        config (Config): Recipe with all defaults applied.
        device (torch.device): Resolved training device.
    """
    environment = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    root = Path(__file__).resolve().parents[2]
    if Path(root, ".git").exists():
        try:
            environment["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            environment["commit"] = None
    Path(run, "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    Path(run, "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")


def record_epoch(run: Path, progress: Progress, evaluation: "Evaluation", tensorboard: "SummaryWriter") -> None:
    """Report the same validation scores to the console, TensorBoard and CSV.

    Args:
        run (Path): Experiment directory.
        progress (Progress): Completed epoch, dataset averages and running best scores.
        evaluation (Evaluation): Per-dataset scores and their equally weighted means.
        tensorboard (SummaryWriter): Event writer for the current run.
    """
    row = asdict(progress)
    for name, scores in [*evaluation["datasets"].items(), (None, evaluation["mean"])]:
        for metric, value in scores.items():
            key = f"{name}/{metric}" if name else metric
            row[key] = value
            tensorboard.add_scalar(f"validation/{key}", value, progress.epoch)
        print(f"Epoch {progress.epoch} {name or 'Mean'} PSNR {scores['psnr']:.4f} SSIM {scores['ssim']:.6f}")
    with Path(run, "metrics.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
