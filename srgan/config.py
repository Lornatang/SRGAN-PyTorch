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

SUPPORTED_SCALES = (2, 4, 8)
PRETRAINED_DIR = Path("results", "pretrained_models")
TRAIN_DIR = Path("results", "train")


def _validate_int(name: str, value: int, minimum: int = 1) -> None:
    """Require an integer in range and reject booleans.

    Args:
        name (str): Configuration field to report.
        value (int): Field value to check.
        minimum (int): Inclusive lower bound.

    Raises:
        ValueError: If the value is not an integer or is below the minimum.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_scale(scale: int) -> None:
    """Check a super-resolution factor before building a model or resizing.

    Args:
        scale (int): Requested integer magnification.

    Raises:
        ValueError: If the scale is unsupported.
    """
    if type(scale) is not int or scale not in SUPPORTED_SCALES:
        raise ValueError(f"scale must be one of {SUPPORTED_SCALES}")


@dataclass(frozen=True)
class DatasetSource:
    """Identify one Parquet split on the Hub or in a local snapshot.

    Attributes:
        dataset (str): Hub repository ID or path to a local snapshot directory.
        split (str): Split prefix used in the Parquet filenames.
        revision (str | None): Hub commit, tag or branch. Leave unset for local snapshots.
    """

    dataset: str
    split: str = "test"
    revision: str | None = None

    def __post_init__(self) -> None:
        """Validate the source fields before resolving any files.

        Raises:
            ValueError: If the dataset, split or optional revision is invalid.
        """
        if not isinstance(self.dataset, str) or not self.dataset.strip() or Path(self.dataset).name in ("", ".."):
            raise ValueError("Expected a named dataset or snapshot")
        if not isinstance(self.split, str) or not self.split.replace("_", "").isalnum():
            raise ValueError("Invalid dataset split")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("Invalid dataset revision")

    @property
    def name(self) -> str:
        """The repository or directory basename used in evaluation reports.

        Returns:
            str: Name used in reports and saved runs.
        """
        return Path(self.dataset).name


@dataclass(frozen=True)
class BenchmarkSource(DatasetSource):
    """Define the checks applied to one paired evaluation split.

    Attributes:
        degradation: Required degradation label for each selected pair.
        expected_count: Required number of pairs at the chosen scale, if specified.
    """

    degradation: str = "bicubic"
    expected_count: int | None = None

    def __post_init__(self) -> None:
        """Validate the split identity and per-scale requirements.

        Raises:
            ValueError: If the degradation or pair count is invalid.
        """
        super().__post_init__()
        if not isinstance(self.degradation, str) or not self.degradation.strip():
            raise ValueError("Expected a degradation label")
        if self.expected_count is not None:
            _validate_int("expected_count", self.expected_count)


@dataclass(frozen=True)
class ModelConfig:
    """Define the generator architecture and its initialization.

    Attributes:
        stage (str): Training objective, either ``srresnet`` or ``srgan``.
        scale (int): Integer upscaling factor of 2, 4 or 8.
        channels (int): Feature width in the generator and initial discriminator layers.
        blocks (int): Number of residual blocks in the generator.
        initial_weights (str | None): Standalone generator weights for a fresh run.
    """

    stage: str = "srresnet"
    scale: int = 4
    channels: int = 64
    blocks: int = 16
    initial_weights: str | None = None

    def __post_init__(self) -> None:
        """Validate the stage, network dimensions and optional starting weights."""
        if self.stage not in ("srresnet", "srgan"):
            raise ValueError("model.stage must be srresnet or srgan")
        validate_scale(self.scale)
        _validate_int("channels", self.channels)
        _validate_int("blocks", self.blocks)
        if self.initial_weights is not None and (not isinstance(self.initial_weights, str) or not self.initial_weights.strip()):
            raise ValueError("Invalid initial_weights")


@dataclass(frozen=True)
class DataConfig:
    """Configure crop sampling, loader workers and batch sizes.

    Attributes:
        train (DatasetSource): Snapshot containing embedded high-resolution images.
        patch_size (int): Side length of each training target in high-resolution pixels.
        batch_size (int): Global training batch size shared across all ranks.
        workers (int): Loader workers per rank. Zero loads samples in the main process.
        prefetch_factor (int): Number of training batches queued per worker.
        validation_batch_size (int): Maximum number of equal-size benchmark pairs per rank and batch.
    """

    train: DatasetSource
    patch_size: int = 96
    batch_size: int = 16
    workers: int = 4
    prefetch_factor: int = 2
    validation_batch_size: int = 8

    def __post_init__(self) -> None:
        """Validate the training source, patch dimensions and loader settings."""
        if not isinstance(self.train, DatasetSource):
            raise ValueError("Provide a training source")
        _validate_int("patch_size", self.patch_size)
        _validate_int("batch_size", self.batch_size)
        _validate_int("workers", self.workers, minimum=0)
        _validate_int("prefetch_factor", self.prefetch_factor)
        _validate_int("validation_batch_size", self.validation_batch_size)


@dataclass(frozen=True)
class TrainingConfig:
    """Configure the training schedule and averaging.

    Attributes:
        epochs (int): Target total number of epochs, including those already completed.
        seed (int): Seed for Python and PyTorch random number generators.
        ema_decay (float | None): Exponential moving average decay. None disables averaging.
        ema_buffers (bool): Average model buffers with the parameters. False copies the live buffers.
        log_interval (int): Number of batches between training loss reports.
    """

    epochs: int = 160
    seed: int = 0
    ema_decay: float | None = 0.999
    ema_buffers: bool = False
    log_interval: int = 100

    def __post_init__(self) -> None:
        """Validate epoch counts, logging frequency and EMA settings."""
        _validate_int("epochs", self.epochs)
        _validate_int("seed", self.seed, minimum=0)
        _validate_int("log_interval", self.log_interval)
        if self.ema_decay is not None and (type(self.ema_decay) not in (int, float) or not 0 <= self.ema_decay < 1):
            raise ValueError("ema_decay must be in [0, 1) or null")
        if type(self.ema_buffers) is not bool:
            raise ValueError("ema_buffers must be true or false")


@dataclass(frozen=True)
class OptimizerConfig:
    """Configure Adam and its optional epoch-based learning rate schedule.

    Attributes:
        lr (float): Initial learning rate for each optimizer.
        eps (float): Constant added to the denominator in the Adam update.
        milestones (tuple[int, ...]): Epochs at which to multiply the learning rate by gamma.
        gamma (float): Learning rate multiplier at each milestone.
    """

    lr: float = 1e-4
    eps: float = 1e-8
    milestones: tuple[int, ...] = ()
    gamma: float = 0.1

    def __post_init__(self) -> None:
        """Require positive Adam parameters and learning rate schedule values."""
        for name, value in (("lr", self.lr), ("eps", self.eps), ("gamma", self.gamma)):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {name}")
        for epoch in self.milestones:
            _validate_int("milestones", epoch)


@dataclass(frozen=True)
class LossConfig:
    """Weight each term in the generator objective.

    Attributes:
        pixel (float): Weight of the mean squared error on raw generator predictions.
        content (float): Weight of the feature reconstruction error from a frozen extractor.
        adversarial (float): Weight of the generator loss from discriminator logits.
    """

    pixel: float = 1.0
    content: float = 0.0
    adversarial: float = 0.0

    def __post_init__(self) -> None:
        """Require finite, nonnegative loss coefficients."""
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")


@dataclass(frozen=True)
class EvaluationConfig:
    """Configure the shared benchmarks for validation and standalone evaluation.

    Attributes:
        selection_metric (str): Maximize PSNR or minimize LPIPS when selecting the best generator.
        y_only (bool): Compute PSNR and SSIM on BT.601 luminance when true and RGB otherwise.
        benchmarks (tuple[BenchmarkSource, ...]): Paired snapshots with equal weight in the selection metric.
    """

    benchmarks: tuple[BenchmarkSource, ...]
    selection_metric: str = "psnr"
    y_only: bool = True

    def __post_init__(self) -> None:
        """Validate benchmark identities, metric selection and color mode."""
        if not self.benchmarks or not all(isinstance(source, BenchmarkSource) for source in self.benchmarks):
            raise ValueError("Provide at least one benchmark")
        if len({source.name.casefold() for source in self.benchmarks}) != len(self.benchmarks):
            raise ValueError("Benchmarks must have unique names")
        if self.selection_metric not in ("psnr", "lpips"):
            raise ValueError("selection_metric must be psnr or lpips")
        if type(self.y_only) is not bool:
            raise ValueError("y_only must be true or false")


@dataclass(frozen=True)
class Config:
    """Combine validated settings for one training or evaluation recipe.

    Attributes:
        model (ModelConfig): Training stage, architecture and initialization.
        data (DataConfig): Training source, patch sampling and batching.
        train (TrainingConfig): Runtime settings and target epoch.
        optimizer (OptimizerConfig): Adam and learning rate schedule settings.
        loss (LossConfig): Generator loss coefficients.
        evaluation (EvaluationConfig): Checkpoint selection and benchmark settings.
    """

    data: DataConfig
    evaluation: EvaluationConfig
    model: ModelConfig = ModelConfig()
    train: TrainingConfig = TrainingConfig()
    optimizer: OptimizerConfig = OptimizerConfig()
    loss: LossConfig = LossConfig()

    def __post_init__(self) -> None:
        """Check patch size and loss constraints shared across recipe sections."""
        if self.data.patch_size % self.model.scale:
            raise ValueError("patch_size must be divisible by scale")
        loss = self.loss
        if self.model.stage == "srresnet" and (not loss.pixel or loss.content or loss.adversarial):
            raise ValueError("SRResNet requires only a positive pixel loss")
        if self.model.stage == "srgan" and (loss.pixel or not loss.content or not loss.adversarial):
            raise ValueError("SRGAN requires VGG and adversarial losses only")

    @property
    def name(self) -> str:
        """The stage and scale identifier shared by runs and published weights.

        Returns:
            str: Name used in reports and saved runs.
        """
        return f"{self.model.stage}-x{self.model.scale}"

    def build_resume_settings(self) -> dict:
        """Collect the settings that must match when resuming a run.

        Returns:
            dict: Recipe fields that affect the training state or checkpoint selection.
                The target epoch, logging, I/O settings and initial weights may change between invocations.
        """
        settings = asdict(self)
        for section, name in (
            ("model", "initial_weights"),
            ("train", "epochs"),
            ("train", "log_interval"),
            ("data", "workers"),
            ("data", "prefetch_factor"),
            ("data", "validation_batch_size"),
        ):
            del settings[section][name]
        return settings


def load_config(path: Config | str | Path) -> Config:
    """Load a nested YAML recipe or reuse an existing configuration.

    Args:
        path (Config | str | Path): Validated configuration, built-in recipe name or path to a YAML file.

    Returns:
        Config: Recipe with defaults applied and cross-section constraints checked.

    Raises:
        OSError: If the recipe cannot be read.
        yaml.YAMLError: If the file contains malformed YAML.
        ValueError: If the top level is not a mapping or a recipe field is unknown or invalid.
    """
    if isinstance(path, Config):
        return path
    recipe = Path(path)
    if not recipe.suffix and recipe.name == str(path) and not recipe.is_file():
        recipe = Path(__file__).with_name("configs") / f"{recipe.name}.yaml"
    values = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    try:
        data = values.pop("data")
        data["train"] = DatasetSource(**data["train"])
        evaluation = values.pop("evaluation")
        evaluation["benchmarks"] = tuple(BenchmarkSource(**item) for item in evaluation["benchmarks"])
        optimizer = values.pop("optimizer", {})
        if "milestones" in optimizer:
            optimizer["milestones"] = tuple(optimizer["milestones"])
        return Config(
            model=ModelConfig(**values.pop("model", {})),
            data=DataConfig(**data),
            train=TrainingConfig(**values.pop("train", {})),
            optimizer=OptimizerConfig(**optimizer),
            loss=LossConfig(**values.pop("loss", {})),
            evaluation=EvaluationConfig(**evaluation),
            **values,
        )
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(f"Invalid recipe {path}: {error}") from error
