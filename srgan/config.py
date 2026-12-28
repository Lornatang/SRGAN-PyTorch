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
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import yaml

from .models import Discriminator

PRETRAINED_DIR = Path("results/pretrained_models")
TRAIN_DIR = Path("results/train")


@dataclass(frozen=True)
class Config:
    """Specify a training stage and its data, optimization and runtime settings.

    Relative paths resolve from the working directory. Each validation root
    contains matching lr and gt folders under the selected scale directory.
    """

    stage: str = "srresnet"
    scale: int = 4
    channels: int = 64
    blocks: int = 16
    train_dir: str = "datasets/ImageNet"
    validation_dirs: tuple[str, ...] = ("datasets/Set5", "datasets/Set14")
    initial_weights: str | None = None
    epochs: int = 90
    batch_size: int = 16
    patch_size: int = 96
    workers: int = 4
    learning_rate: float = 1e-4
    adam_eps: float = 1e-8
    lr_milestones: tuple[int, ...] = ()
    lr_gamma: float = 0.5
    pixel_weight: float = 1.0
    content_weight: float = 1.0
    adversarial_weight: float = 0.001
    ema_decay: float | None = 0.999
    seed: int = 0
    amp: bool = True
    compile: bool = False
    y_only: bool = True
    log_interval: int = 100

    def __post_init__(self) -> None:
        """Check the model and training constraints before allocating resources."""
        if self.stage not in ("srresnet", "srgan"):
            raise ValueError("stage must be srresnet or srgan")
        for name in ("scale", "channels", "blocks", "epochs", "batch_size", "patch_size", "log_interval", "workers", "seed"):
            value = getattr(self, name)
            minimum = 0 if name in ("workers", "seed") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.scale not in (2, 4, 8) or self.patch_size % self.scale:
            raise ValueError("scale must be 2, 4 or 8 and divide patch_size")
        if not isinstance(self.validation_dirs, (list, tuple)) or not self.validation_dirs:
            raise ValueError("validation_dirs must list at least one dataset root")
        if any(not isinstance(root, str) or Path(root).name.strip() in ("", "..") for root in self.validation_dirs):
            raise ValueError("validation_dirs must contain named dataset directories")
        if len({Path(root).name.casefold() for root in self.validation_dirs}) != len(self.validation_dirs):
            raise ValueError("validation_dirs must have unique dataset names")
        object.__setattr__(self, "validation_dirs", tuple(self.validation_dirs))
        for name in ("train_dir", "initial_weights"):
            path = getattr(self, name)
            if name == "initial_weights" and path is None:
                continue
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"Invalid path for {name}")
        if self.stage == "srgan" and self.patch_size != Discriminator.crop_size:
            raise ValueError("SRGAN requires patch_size 96")
        for name in ("learning_rate", "adam_eps", "lr_gamma", "pixel_weight", "content_weight", "adversarial_weight"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
            if value == 0 and name in ("learning_rate", "adam_eps", "lr_gamma"):
                raise ValueError(f"Invalid {name}")
        if self.ema_decay is not None and (type(self.ema_decay) not in (int, float) or not 0 <= self.ema_decay < 1):
            raise ValueError("ema_decay must be in [0, 1) or null")
        if any(type(step) is not int or step < 1 for step in self.lr_milestones):
            raise ValueError("lr_milestones must contain positive epoch numbers")
        for name in ("amp", "compile", "y_only"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be true or false")

    @property
    def name(self) -> str:
        """Return the name shared by the recipe, run and published weights.

        Returns:
            str: Recipe name such as srgan-x4.
        """
        return f"{self.stage}-x{self.scale}"

    def resume_settings(self) -> dict:
        """Return settings affecting the training state, allowing a longer run.

        Returns:
            dict: Settings used to validate a resumed run.
        """
        settings = asdict(self)
        for field in ("initial_weights", "epochs", "log_interval", "workers"):
            del settings[field]
        return settings


def load_config(path: Config | str | Path) -> Config:
    """Load a YAML recipe and reject unknown settings.

    Args:
        path (Config | str | Path): Recipe file or validated configuration.

    Returns:
        Config: Validated configuration with defaults applied.
    """
    if isinstance(path, Config):
        return path
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    try:
        if "lr_milestones" in values:
            values["lr_milestones"] = tuple(values["lr_milestones"])
        return Config(**values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid recipe {path}: {error}") from error
