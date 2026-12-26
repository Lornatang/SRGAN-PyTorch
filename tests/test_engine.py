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
"""Run both training stages, validation and prediction with local synthetic images."""

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

from srgan.config import Config


@pytest.fixture
def recipe(tmp_path):
    """Prepare a nonuniform RGB patch and a matching validation pair.

    Args:
        tmp_path: Test data root.

    Returns:
        A one-batch CPU training configuration.
    """
    image = np.random.default_rng(4).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    for name, data in [("train", image), ("GT", image), ("LR", cv2.resize(image, (48, 48)))]:
        directory = tmp_path / name
        directory.mkdir()
        assert cv2.imwrite(str(directory / "a.png"), data)
    return Config(
        scale=2,
        channels=8,
        blocks=1,
        train_dir=str(tmp_path / "train"),
        validation_dir=str(tmp_path),
        workers=0,
        batch_size=1,
        epochs=1,
        lr_milestones=(1,),
    )


@pytest.mark.parametrize("stage", ["srgan", "srresnet"])
def test_training_and_resume(recipe, tmp_path, stage):
    """Resume both stages and preserve the step, EMA, schedules and scores.

    Args:
        recipe: Small CPU experiment.
        tmp_path: Artifact directory.
        stage: Selected training objective.
    """
    from srgan import evaluate, train

    config = replace(recipe, stage=stage)
    features = nn.AvgPool2d(2)
    run = train(config, device="cpu", output=tmp_path, features=features)
    first = torch.load(run / "last.pt", weights_only=True)
    assert first["progress"]["epoch"] == 1
    assert first["states"]["ema"]["n_averaged"] == 1
    assert first["states"]["generator_scheduler"]["last_epoch"] == 1
    if stage == "srgan":
        assert first["states"]["discriminator_scheduler"]["last_epoch"] == 1
        assert first["states"]["discriminator_optimizer"]["state"]
        assert (run / "discriminator.pt").is_file()
    assert (run / "best.pt").is_file()
    assert (run / "config.yaml").is_file() and (run / "environment.json").is_file()
    scores = evaluate(config, weights=run / "generator.pt", device="cpu", output=tmp_path / "images")
    assert scores["psnr"] == pytest.approx(first["progress"]["psnr"])
    assert (tmp_path / "images/a.png").is_file()
    resumed = train(replace(config, epochs=2), resume=run / "last.pt", device="cpu", output=tmp_path, features=features)
    last = torch.load(resumed / "last.pt", weights_only=True)
    assert last["progress"]["epoch"] == 2 and last["progress"]["step"] == 2
    assert last["progress"]["best_psnr"] >= first["progress"]["best_psnr"]
    assert last["states"]["generator_scheduler"]["last_epoch"] == 2
    if stage == "srgan":
        assert last["states"]["discriminator_scheduler"]["last_epoch"] == 2
    assert last["states"]["ema"]["n_averaged"] == 2
    assert len((run / "metrics.csv").read_text().splitlines()) == 3
    assert any(not torch.equal(value, first["states"]["generator"][name]) for name, value in last["states"]["generator"].items() if "weight" in name)


def test_predictor_handles_arrays_files_and_folders(recipe, tmp_path):
    """Apply a portable generator from memory or disk with consistent pixel order.

    Args:
        recipe: Fixture containing one LR image.
        tmp_path: Output directory.
    """
    from srgan import Predictor
    from srgan.models import Generator
    from srgan.utils.checkpoint import save_weights

    path = tmp_path / "net.pt"
    save_weights(path, Generator(2, 8, 1))
    predictor = Predictor(path, device="cpu")
    source = Path(recipe.validation_dir) / "LR/a.png"
    result = predictor(cv2.imread(str(source)))
    assert result.shape == (96, 96, 3)
    predictor.predict(source, tmp_path / "one.png")
    predictor.predict(source.parent, tmp_path / "many")
    for target in (tmp_path / "one.png", tmp_path / "many/a.png"):
        np.testing.assert_array_equal(cv2.imread(str(target)), result)


def test_command_line(recipe, tmp_path, monkeypatch, capsys):
    """Train, score and predict with the same portable weights through the CLI.

    Args:
        recipe: Small training experiment.
        tmp_path: Working directory.
        monkeypatch: Test fixture isolating the default result paths.
        capsys: Text capture for metric reporting.
    """
    from dataclasses import asdict

    import yaml

    from srgan.cli import main

    monkeypatch.chdir(tmp_path)
    config = tmp_path / "small.yaml"
    config.write_text(yaml.safe_dump(asdict(recipe)))
    main(["train", "--config", str(config), "--device", "cpu"])
    paths = list(Path("results/train/srresnet-x2").glob("*/generator.pt"))
    assert len(paths) == 1
    main(["evaluate", "--config", str(config), "--weights", str(paths[0]), "--device", "cpu"])
    assert "psnr" in capsys.readouterr().out
    main(["predict", "--input", "LR/a.png", "--output", "out.png", "--weights", str(paths[0]), "--device", "cpu"])
    assert cv2.imread("out.png").shape == (96, 96, 3)


def test_resumed_training_matches_continuous_run(recipe, tmp_path):
    """Check that the second epoch sees the same updates after restarting.

    Args:
        recipe: Small CPU training configuration.
        tmp_path: Temporary run root.
    """
    from srgan import train

    two_epochs = replace(recipe, epochs=2)
    continuous = train(two_epochs, output=tmp_path, device="cpu")
    split = train(recipe, output=tmp_path, device="cpu")
    train(two_epochs, resume=split / "last.pt", device="cpu")
    expected = torch.load(continuous / "last.pt", weights_only=True)
    actual = torch.load(split / "last.pt", weights_only=True)
    torch.testing.assert_close(actual["states"], expected["states"], rtol=0, atol=0)
    assert actual["progress"] == expected["progress"]


def test_prediction_cannot_replace_input(recipe):
    """Protect a prediction source from in-place overwrites.

    Args:
        recipe: Synthetic evaluation image pair.
    """
    from srgan import Predictor
    from srgan.models import Generator
    from srgan.utils.checkpoint import save_weights

    root = Path(recipe.validation_dir)
    save_weights(root / "net.pt", Generator(2, 8, 1))
    predictor = Predictor(root / "net.pt", device="cpu")
    source = root / "LR/a.png"
    with pytest.raises(ValueError):
        predictor.predict(source, source)
