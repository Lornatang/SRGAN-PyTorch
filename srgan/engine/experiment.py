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
"""Persist the effective recipe, environment and epoch history."""

import csv
import json
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path

import torch
import torchvision
import yaml

from srgan.config import Config
from srgan.utils.checkpoint import Progress


def record_run(run: Path, config: Config, device: torch.device) -> None:
    """Write the effective configuration and runtime metadata.

    Args:
        run: Directory for this experiment.
        config: Recipe with all defaults applied.
        device: Resolved training device.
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
    if (root / ".git").exists():
        try:
            environment["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            environment["commit"] = None
    (run / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    (run / "config.yaml").write_text(yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8")


def record_epoch(run: Path, progress: Progress) -> None:
    """Append validation results to the run history.

    Args:
        run: Experiment directory.
        progress: Completed epoch and running best scores.
    """
    row = asdict(progress)
    with (run / "metrics.csv").open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
