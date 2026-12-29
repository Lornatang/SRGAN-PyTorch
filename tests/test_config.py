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

from srgan.config import Config, DataConfig, DatasetSource, EvaluationConfig, LossConfig, ModelConfig, OptimizerConfig, TrainingConfig, load_config

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("stage", ["srresnet", "srgan"])
@pytest.mark.parametrize("scale", [2, 4, 8])
def test_config_round_trips_published_recipes(stage, scale, tmp_path):
    """Check the published recipe settings and round-trip them through YAML.

    Args:
        stage (str): Model stage named in the recipe.
        scale (int): Upscaling factor under test.
        tmp_path (Path): Temporary directory for the serialized recipe.
    """
    config = load_config(Path(ROOT, "configs", f"{stage}-x{scale}.yaml"))
    assert config.name == f"{stage}-x{scale}"
    assert config.model.scale == scale and config.model.stage == stage
    assert config.data.train.dataset == "ChangyuLiu/ImageNet"
    assert config.data.train.split == "validation"
    assert config.data.train.revision and config.data.holdout == 100
    assert config.data.prefetch_factor == 2 and config.data.validation_batch_size == 8
    assert config.evaluation.benchmarks == EvaluationConfig().benchmarks
    assert [s.name for s in config.evaluation.benchmarks] == ["Set5", "Set14", "BSD100"]
    assert all(s.split == "test" and s.revision for s in config.evaluation.benchmarks)
    assert config.optimizer.eps == (1e-8 if scale == 4 else 1e-4)
    assert config.model.channels == 64 and config.model.blocks == 16
    assert config.data.patch_size == 96 and config.data.batch_size == 16
    assert config.train.ema_decay == 0.999 and not config.train.ema_buffers
    assert config.optimizer.lr == 1e-4
    batches = (4891 - config.data.holdout) // config.data.batch_size
    if stage == "srgan":
        assert config.loss == LossConfig(0, 1, 0.001)
        assert config.model.initial_weights == f"results/pretrained_models/srresnet-x{scale}.pt"
        assert config.evaluation.selection_metric == "lpips"
        assert config.train.epochs == 670 and config.optimizer.milestones == (335,)
        assert config.optimizer.gamma == 0.1
        first = config.optimizer.milestones[0]
        for duration in (first, config.train.epochs - first):
            assert (duration - 1) * batches < 100_000 <= duration * batches
    else:
        assert config.evaluation.selection_metric == "psnr"
        assert config.loss == LossConfig(1, 0, 0) and not config.optimizer.milestones
        assert config.train.epochs == 3345
        assert (config.train.epochs - 1) * batches < 1_000_000 <= config.train.epochs * batches
    saved = Path(tmp_path, "recipe.yaml")
    saved.write_text(yaml.safe_dump(asdict(config)))
    assert load_config(saved) == config


@pytest.mark.parametrize(
    "options",
    [
        {"model": ModelConfig(scale=3)},
        {"data": DataConfig(patch_size=95)},
        {"data": DataConfig(batch_size=0)},
        {"data": DataConfig(workers=-1)},
        {"data": DataConfig(holdout=0)},
        {"data": DataConfig(prefetch_factor=0)},
        {"data": DataConfig(validation_batch_size=False)},
        {"train": TrainingConfig(ema_buffers="false")},
        {"train": TrainingConfig(ema_decay=1)},
        {"optimizer": OptimizerConfig(lr=-1)},
        {"optimizer": OptimizerConfig(eps=False)},
        {"optimizer": OptimizerConfig(milestones=(-2,))},
        {"evaluation": EvaluationConfig(benchmarks=())},
        {"evaluation": EvaluationConfig(selection_metric="unknown")},
        {"evaluation": EvaluationConfig(benchmarks=(DatasetSource("a/Set5"), DatasetSource("b/set5")))},
        {"model": ModelConfig(stage="other")},
        {"loss": LossConfig(content=1)},
        {"loss": LossConfig(pixel=0)},
        {"loss": LossConfig(pixel=float("nan"))},
        {"model": ModelConfig(stage="srgan"), "loss": LossConfig(pixel=0)},
        {"model": ModelConfig(stage="srgan"), "loss": LossConfig(1, 1, 0.001)},
    ],
)
def test_config_rejects_invalid_values(options):
    """Check that invalid values and incompatible settings fail at construction.

    Args:
        options (dict): Section overrides passed to the configuration constructor.
    """
    with pytest.raises(ValueError):
        Config(**options)


@pytest.mark.parametrize(
    "bad",
    [
        "train_dir: old_folder",
        "optimizer: {learing_rate: 0.1}",
        "data: {train: {dataset: x, split: null}}",
        "train: 5",
        "train: {amp: false}",
        "train: {compile: true}",
        "optimizer: {fused: false}",
        "data: {persistent_workers: true}",
    ],
)
def test_load_config_rejects_invalid_yaml(tmp_path, bad):
    """Check that the loader identifies invalid fields and malformed sections.

    Args:
        tmp_path (Path): Temporary directory for the invalid recipe.
        bad (str): YAML text that violates the recipe schema.
    """
    path = Path(tmp_path, "bad.yaml")
    path.write_text(bad)
    with pytest.raises(ValueError, match="Invalid recipe"):
        load_config(path)


def test_resume_settings_ignore_reporting_and_loader_options(sample_config):
    """Verify that only the holdout change affects resume compatibility.

    Args:
        sample_config (Config): Training recipe with three originals and one held-out image.
    """
    settings = sample_config.build_resume_settings()
    loader_data = replace(sample_config.data, workers=3, prefetch_factor=4)
    assert settings == replace(sample_config, evaluation=EvaluationConfig()).build_resume_settings()
    assert settings == replace(sample_config, data=loader_data).build_resume_settings()
    assert settings != replace(sample_config, data=replace(sample_config.data, holdout=2)).build_resume_settings()
