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
    """Prepare a training original and two validation sets with different sizes.

    Args:
        tmp_path: Test data root.

    Returns:
        A one-batch CPU training configuration.
    """
    image = np.random.default_rng(4).integers(0, 256, (107, 123, 3), dtype=np.uint8)
    training = tmp_path / "ImageNet"
    training.mkdir()
    assert cv2.imwrite(str(training / "a.png"), image)
    pairs = [
        ("Set5", "a.png", image[:96, :96]),
        ("Set14", "a.png", np.zeros((96, 96, 3), np.uint8)),
        ("Set14", "b.png", image[4:100, 8:104]),
    ]
    for dataset, name, target in pairs:
        for folder, data in [("gt", target), ("lr", cv2.resize(target, (48, 48)))]:
            directory = tmp_path / dataset / "x2" / folder
            directory.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(directory / name), data)
    return Config(
        scale=2,
        channels=8,
        blocks=1,
        train_dir=str(training),
        validation_dirs=(str(tmp_path / "Set5"), str(tmp_path / "Set14")),
        workers=0,
        batch_size=1,
        epochs=1,
        lr_milestones=(1,),
    )


def test_generator_update_preserves_discriminator_statistics(recipe):
    """Update discriminator statistics only on its own real and fake batches.

    Args:
        recipe: Small training configuration with a single image.
    """
    from srgan.engine.trainer import Trainer

    config = replace(recipe, stage="srgan", pixel_weight=0, content_weight=0, adversarial_weight=1)
    trainer = Trainer(config, torch.device("cpu"), None, nn.AvgPool2d(2))
    before = [p.detach().clone() for p in trainer.generator.parameters()]
    trainer.train_step(torch.rand(2, 3, 48, 48), torch.rand(2, 3, 96, 96))
    counts = [layer.num_batches_tracked.item() for layer in trainer.discriminator.modules() if isinstance(layer, nn.BatchNorm2d)]
    assert set(counts) == {2}
    assert any(not torch.equal(old, new) for old, new in zip(before, trainer.generator.parameters(), strict=True))


@pytest.mark.parametrize("stage", ["srgan", "srresnet"])
def test_training_and_resume(recipe, tmp_path, stage):
    """Resume both stages and preserve the step, EMA, schedules and scores.

    Args:
        recipe: Small CPU experiment.
        tmp_path: Artifact directory.
        stage: Selected training objective.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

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
    assert set(scores["datasets"]) == {"Set5", "Set14"}
    events = EventAccumulator(str(run / "tensorboard")).Reload()
    with (run / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    for name, values in scores["datasets"].items():
        assert (tmp_path / "images" / name / "a.png").is_file()
        for metric, value in values.items():
            assert float(row[f"{name}/{metric}"]) == pytest.approx(value)
            assert events.Scalars(f"validation/{name}/{metric}")[0].value == pytest.approx(value)
    for metric in ("psnr", "ssim"):
        left, right = (values[metric] for values in scores["datasets"].values())
        assert left != pytest.approx(right)
        mean = (left + right) / 2
        assert scores["mean"][metric] == pytest.approx(mean)
        assert first["progress"][f"best_{metric}"] == pytest.approx(mean)
        assert float(row[metric]) == pytest.approx(mean)
        assert events.Scalars(f"validation/{metric}")[0].value == pytest.approx(mean)
    resumed = train(replace(config, epochs=2), resume=run / "last.pt", device="cpu", output=tmp_path, features=features)
    last = torch.load(resumed / "last.pt", weights_only=True)
    assert last["progress"]["epoch"] == 2 and last["progress"]["step"] == 2
    best = evaluate(config, weights=run / "best.pt", device="cpu")
    best_psnr = max(first["progress"]["psnr"], last["progress"]["psnr"])
    assert best["mean"]["psnr"] == pytest.approx(best_psnr)
    assert last["progress"]["best_psnr"] == pytest.approx(best_psnr)
    assert last["states"]["generator_scheduler"]["last_epoch"] == 2
    if stage == "srgan":
        assert last["states"]["discriminator_scheduler"]["last_epoch"] == 2
    assert last["states"]["ema"]["n_averaged"] == 2
    assert len((run / "metrics.csv").read_text().splitlines()) == 3
    assert any(not torch.equal(value, first["states"]["generator"][name]) for name, value in last["states"]["generator"].items() if "weight" in name)


def test_validation_selection_and_resume(recipe, tmp_path):
    """Keep dataset metrics distinct from running maxima and protect the selection criteria.

    Args:
        recipe: Small CPU recipe with two datasets.
        tmp_path: Run and image directory.
    """
    from srgan import evaluate, load_config, train

    first, second = map(Path, recipe.validation_dirs)
    other = second.rename(tmp_path / "best")
    config = replace(recipe, validation_dirs=(str(first), str(other)))
    run = train(config, output=tmp_path, device="cpu")
    assert load_config(run / "config.yaml") == config
    with (run / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["best_psnr"] == row["psnr"]
    single = replace(config, validation_dirs=(str(other),))
    scores = evaluate(single, weights=run / "best.pt", device="cpu")
    assert scores["datasets"] == {"best": scores["mean"]}
    assert float(row["best/psnr"]) == pytest.approx(scores["mean"]["psnr"])
    with pytest.raises(ValueError, match="configuration"):
        train(replace(single, epochs=2), resume=run / "last.pt", device="cpu")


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
    source = Path(recipe.validation_dirs[0]) / "x2/lr/a.png"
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
    log = capsys.readouterr().out
    assert "Set5" in log and "Set14" in log
    main(["evaluate", "--config", str(config), "--weights", str(paths[0]), "--device", "cpu"])
    scores = json.loads(capsys.readouterr().out)
    assert set(scores["datasets"]) == {"Set5", "Set14"}
    assert set(scores["mean"]) == {"psnr", "ssim"}
    main(["predict", "--input", "Set5/x2/lr/a.png", "--output", "out.png", "--weights", str(paths[0]), "--device", "cpu"])
    assert cv2.imread("out.png").shape == (96, 96, 3)


@pytest.mark.parametrize("workers", [0, 1])
def test_resumed_training_matches_continuous_run(recipe, tmp_path, workers):
    """Reproduce random crops and updates when resuming at an epoch boundary.

    Args:
        recipe: Small CPU training configuration.
        tmp_path: Temporary run root.
        workers: Number of subprocesses sampling training patches.
    """
    from srgan import train

    recipe = replace(recipe, workers=workers)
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

    root = Path(recipe.validation_dirs[0]) / "x2"
    save_weights(root / "net.pt", Generator(2, 8, 1))
    predictor = Predictor(root / "net.pt", device="cpu")
    source = root / "lr/a.png"
    with pytest.raises(ValueError):
        predictor.predict(source, source)
