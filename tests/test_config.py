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
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import yaml

from srgan.config import (
    BenchmarkSource,
    Config,
    DataConfig,
    DatasetSource,
    EvaluationConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
    load_config,
)

TRAIN = DatasetSource("org/train")
BENCHMARK = BenchmarkSource("org/test")


@pytest.mark.parametrize("stage", ["srresnet", "srgan"])
@pytest.mark.parametrize("scale", [2, 4, 8])
def test_config_round_trips_published_recipes(stage: str, scale: int, tmp_path: Path) -> None:
    """Check the published recipe settings and round-trip them through YAML.

    Args:
        stage (str): Model stage named in the recipe.
        scale (int): Upscaling factor under test.
        tmp_path (Path): Temporary directory for the serialized recipe.
    """
    config = load_config(f"{stage}-x{scale}")
    assert config.name == f"{stage}-x{scale}"
    assert config.model.scale == scale and config.model.stage == stage
    assert config.data.train.dataset == "ChangyuLiu/ImageNet"
    assert config.data.train.split == "train"
    assert config.data.train.revision == "4c595879ec3803f9f5d8458a6f7f0e9e97d856aa"
    assert config.data.prefetch_factor == 2 and config.data.validation_batch_size == 8
    assert [src.expected_count for src in config.evaluation.benchmarks] == [5, 14, 100]
    assert all(src.degradation == "bicubic" for src in config.evaluation.benchmarks)
    assert [s.name for s in config.evaluation.benchmarks] == ["Set5", "Set14", "BSD100"]
    assert all(s.split == "test" and s.revision for s in config.evaluation.benchmarks)
    assert config.optimizer.eps == (1e-8 if scale == 4 else 1e-4)
    assert config.model.channels == 64 and config.model.blocks == 16
    assert config.data.patch_size == 96 and config.data.batch_size == 16
    assert config.train.ema_decay == 0.999 and not config.train.ema_buffers
    assert config.optimizer.lr == 1e-4
    batches = 100_000 // config.data.batch_size
    assert batches == 6250
    if stage == "srgan":
        assert config.loss == LossConfig(0, 1, 0.001)
        assert config.model.initial_weights == f"results/pretrained_models/srresnet-x{scale}.pt"
        assert config.evaluation.selection_metric == "lpips"
        assert config.train.epochs == 32 and config.optimizer.milestones == (16,)
        assert config.optimizer.gamma == 0.1
        first = config.optimizer.milestones[0]
        for duration in (first, config.train.epochs - first):
            assert duration * batches == 100_000
    else:
        assert config.evaluation.selection_metric == "psnr"
        assert config.loss == LossConfig(1, 0, 0) and not config.optimizer.milestones
        assert config.train.epochs == 160
        assert config.train.epochs * batches == 1_000_000
    saved = Path(tmp_path, "recipe.yaml")
    saved.write_text(yaml.safe_dump(asdict(config)))
    assert load_config(saved) == config


@pytest.mark.parametrize(
    "section,values",
    [
        (ModelConfig, {"scale": 3}),
        (ModelConfig, {"scale": 4.0}),
        (ModelConfig, {"stage": "other"}),
        (ModelConfig, {"channels": False}),
        (ModelConfig, {"initial_weights": " "}),
        (DataConfig, {"train": TRAIN, "batch_size": 0}),
        (DataConfig, {"train": TRAIN, "workers": -1}),
        (DataConfig, {"train": TRAIN, "prefetch_factor": 0}),
        (DataConfig, {"train": TRAIN, "validation_batch_size": False}),
        (TrainingConfig, {"ema_buffers": "false"}),
        (TrainingConfig, {"ema_decay": 1}),
        (TrainingConfig, {"seed": -1}),
        (OptimizerConfig, {"lr": -1}),
        (OptimizerConfig, {"eps": False}),
        (OptimizerConfig, {"milestones": (-2,)}),
        (EvaluationConfig, {"benchmarks": ()}),
        (EvaluationConfig, {"benchmarks": (BENCHMARK,), "selection_metric": "unknown"}),
        (EvaluationConfig, {"benchmarks": (BenchmarkSource("a/Set5"), BenchmarkSource("b/set5"))}),
        (EvaluationConfig, {"benchmarks": (BENCHMARK,), "y_only": 1}),
        (LossConfig, {"pixel": float("nan")}),
        (LossConfig, {"adversarial": -1}),
    ],
)
def test_config_section_rejects_invalid_values(section: type, values: dict) -> None:
    """Validate individual sections before assembling a recipe.

    Args:
        section (type): Configuration class to instantiate.
        values (dict): Invalid field values.
    """
    with pytest.raises(ValueError):
        section(**values)


@pytest.mark.parametrize(
    "options",
    [
        {"data": DataConfig(train=TRAIN, patch_size=95)},
        {"loss": LossConfig(content=1)},
        {"loss": LossConfig(pixel=0)},
        {"model": ModelConfig(stage="srgan"), "loss": LossConfig(pixel=0)},
        {"model": ModelConfig(stage="srgan"), "loss": LossConfig(1, 1, 0.001)},
    ],
)
def test_config_rejects_incompatible_sections(options: dict) -> None:
    """Reject valid sections that conflict with the model stage or scale.

    Args:
        options (dict): Section overrides for the base recipe.
    """
    with pytest.raises(ValueError):
        Config(**({"data": DataConfig(TRAIN), "evaluation": EvaluationConfig((BENCHMARK,))} | options))


@pytest.mark.parametrize(
    "bad",
    [
        "evaluation: {benchmarks: [{dataset: a, expected_count: 0}]}",
        "evaluation: {benchmarks: [{dataset: a, degradation: ''}]}",
        "optimizer: {lr: -1}",
        "data: {train: {dataset: x, split: null}}",
        "train: 5",
        "model: {scal: 4}",
        "data: {}",
        "evaluation: {}",
    ],
)
def test_load_config_rejects_invalid_yaml(tmp_path: Path, bad: str) -> None:
    """Check that the loader identifies invalid fields and malformed sections.

    Args:
        tmp_path (Path): Temporary directory for the invalid recipe.
        bad (str): YAML text that violates the recipe schema.
    """
    path = Path(tmp_path, "bad.yaml")
    values = asdict(load_config("srgan-x4"))
    values.update(yaml.safe_load(bad))
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="Invalid recipe"):
        load_config(path)


def test_resume_settings_require_matching_benchmarks(sample_config: Config) -> None:
    """Require the same selection benchmarks while allowing loader tuning.

    Args:
        sample_config (Config): Training recipe with two local benchmarks.
    """
    settings = sample_config.build_resume_settings()
    loader_data = replace(sample_config.data, workers=3, prefetch_factor=4, validation_batch_size=1)
    assert settings != replace(sample_config, evaluation=EvaluationConfig((BENCHMARK,))).build_resume_settings()
    assert settings == replace(sample_config, data=loader_data).build_resume_settings()
