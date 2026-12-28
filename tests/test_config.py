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
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("stage", ["srresnet", "srgan"])
@pytest.mark.parametrize("scale", [2, 4, 8])
def test_recipe(stage, scale):
    """Load each supplied recipe and infer its associated model.

    Args:
        stage (str): Reconstruction or adversarial training stage.
        scale (int): Upscale factor.
    """
    from srgan.config import load_config

    config = load_config(Path(ROOT, "configs", f"{stage}-x{scale}.yaml"))
    assert config.scale == scale and config.stage == stage
    assert config.name == f"{stage}-x{scale}"
    assert config.train_dir == "datasets/ImageNet"
    assert config.validation_dirs == ("datasets/Set5", "datasets/Set14")
    assert config.epochs == (90 if stage == "srresnet" else 18)
    assert config.adam_eps == (1e-8 if scale == 4 else 1e-4)
    assert config.patch_size % scale == 0


@pytest.mark.parametrize(
    "options", [{"scale": 3}, {"patch_size": 95}, {"batch_size": 0}, {"workers": -1}, {"stage": "unknown"}, {"learning_rate": -1}]
)
def test_invalid_training_settings(options):
    """Reject invalid settings before starting an experiment.

    Args:
        options (dict): Invalid field overrides.
    """
    from srgan.config import Config

    with pytest.raises(ValueError):
        Config(**options)


def test_unknown_option_has_a_useful_error(tmp_path):
    """Point out a misspelled option.

    Args:
        tmp_path (Path): Temporary recipe directory.
    """
    from srgan.config import load_config

    path = Path(tmp_path, "invalid.yaml")
    path.write_text("learing_rate: 0.1")
    with pytest.raises(ValueError, match="learing_rate"):
        load_config(path)


def test_artifact_locations():
    """Use separate project directories for published and trained models."""
    from srgan.config import PRETRAINED_DIR, TRAIN_DIR, load_config

    assert PRETRAINED_DIR == Path("results/pretrained_models")
    assert TRAIN_DIR == Path("results/train")
    config = load_config(Path(ROOT, "configs", "srgan-x4.yaml"))
    assert Path(config.initial_weights) == Path(PRETRAINED_DIR, "srresnet-x4.pt")


def test_default_dataset_paths():
    """Use the datasets directory for training and scale-specific validation."""
    from srgan import Config

    config = Config(scale=8)
    assert config.train_dir == "datasets/ImageNet"
    assert config.validation_dirs == ("datasets/Set5", "datasets/Set14")


@pytest.mark.parametrize("directories", [[], [" "], [None], [".."], "Set5", {"Set5": "data"}, ["a/Set5", "b/set5"]])
def test_invalid_validation_directories(directories):
    """Reject empty or ambiguous validation sets before training.

    Args:
        directories (list): Invalid dataset roots or colliding dataset names.
    """
    from srgan import Config

    with pytest.raises(ValueError, match="validation_dirs"):
        Config(validation_dirs=directories)


@pytest.mark.parametrize("name", ["amp", "learning_rate", "content_weight", "ema_decay"])
def test_wrong_scalar_types_are_invalid(name):
    """Reject text in numeric and Boolean settings with a configuration error.

    Args:
        name (str): Setting to validate.
    """
    from srgan import Config

    with pytest.raises(ValueError, match=name):
        Config(**{name: "invalid"})
