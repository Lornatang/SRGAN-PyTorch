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
        tmp_path (Path): Test data root.

    Returns:
        Config: One-batch CPU training configuration.
    """
    image = np.random.default_rng(4).integers(0, 256, (107, 123, 3), dtype=np.uint8)
    training = Path(tmp_path, "ImageNet")
    training.mkdir()
    assert cv2.imwrite(str(Path(training, "a.png")), image)
    pairs = [
        ("Set5", "a.png", image[:96, :96]),
        ("Set14", "a.png", np.zeros((96, 96, 3), np.uint8)),
        ("Set14", "b.png", image[4:100, 8:104]),
    ]
    for dataset, name, target in pairs:
        for folder, data in [("gt", target), ("lr", cv2.resize(target, (48, 48)))]:
            directory = Path(tmp_path, dataset, "x2", folder)
            directory.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(Path(directory, name)), data)
    return Config(
        scale=2,
        channels=8,
        blocks=1,
        train_dir=str(training),
        validation_dirs=(str(Path(tmp_path, "Set5")), str(Path(tmp_path, "Set14"))),
        workers=0,
        batch_size=1,
        epochs=1,
        lr_milestones=(1,),
    )


def test_generator_update_preserves_discriminator_statistics(recipe):
    """Update discriminator statistics only on its own real and fake batches.

    Args:
        recipe (Config): Small training configuration with a single image.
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
        recipe (Config): Small CPU experiment.
        tmp_path (Path): Artifact directory.
        stage (str): Selected training objective.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from srgan import evaluate, train

    config = replace(recipe, stage=stage)
    features = nn.AvgPool2d(2)
    run = train(config, device="cpu", output=tmp_path, features=features)
    first = torch.load(Path(run, "last.pt"), weights_only=True)
    assert first["progress"]["epoch"] == 1
    assert first["states"]["ema"]["n_averaged"] == 1
    assert first["states"]["generator_scheduler"]["last_epoch"] == 1
    if stage == "srgan":
        assert first["states"]["discriminator_scheduler"]["last_epoch"] == 1
        assert first["states"]["discriminator_optimizer"]["state"]
        assert Path(run, "discriminator.pt").is_file()
    assert Path(run, "best.pt").is_file()
    assert Path(run, "config.yaml").is_file() and Path(run, "environment.json").is_file()
    scores = evaluate(config, weights=Path(run, "generator.pt"), device="cpu", output=Path(tmp_path, "images"))
    assert set(scores["datasets"]) == {"Set5", "Set14"}
    events = EventAccumulator(str(Path(run, "tensorboard"))).Reload()
    with Path(run, "metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    for name, values in scores["datasets"].items():
        assert Path(tmp_path, "images", name, "a.png").is_file()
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
    resumed = train(replace(config, epochs=2), resume=Path(run, "last.pt"), device="cpu", output=tmp_path, features=features)
    last = torch.load(Path(resumed, "last.pt"), weights_only=True)
    assert last["progress"]["epoch"] == 2 and last["progress"]["step"] == 2
    best = evaluate(config, weights=Path(run, "best.pt"), device="cpu")
    best_psnr = max(first["progress"]["psnr"], last["progress"]["psnr"])
    assert best["mean"]["psnr"] == pytest.approx(best_psnr)
    assert last["progress"]["best_psnr"] == pytest.approx(best_psnr)
    assert last["states"]["generator_scheduler"]["last_epoch"] == 2
    if stage == "srgan":
        assert last["states"]["discriminator_scheduler"]["last_epoch"] == 2
    assert last["states"]["ema"]["n_averaged"] == 2
    assert len(Path(run, "metrics.csv").read_text().splitlines()) == 3
    assert any(not torch.equal(value, first["states"]["generator"][name]) for name, value in last["states"]["generator"].items() if "weight" in name)


def test_validation_selection_and_resume(recipe, tmp_path):
    """Keep dataset metrics distinct from running maxima and protect the selection criteria.

    Args:
        recipe (Config): Small CPU recipe with two datasets.
        tmp_path (Path): Run and image directory.
    """
    from srgan import evaluate, load_config, train

    first, second = map(Path, recipe.validation_dirs)
    other = second.rename(Path(tmp_path, "best"))
    config = replace(recipe, validation_dirs=(str(first), str(other)))
    run = train(config, output=tmp_path, device="cpu")
    assert load_config(Path(run, "config.yaml")) == config
    with Path(run, "metrics.csv").open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert row["best_psnr"] == row["psnr"]
    single = replace(config, validation_dirs=(str(other),))
    scores = evaluate(single, weights=Path(run, "best.pt"), device="cpu")
    assert scores["datasets"] == {"best": scores["mean"]}
    assert float(row["best/psnr"]) == pytest.approx(scores["mean"]["psnr"])
    with pytest.raises(ValueError, match="configuration"):
        train(replace(single, epochs=2), resume=Path(run, "last.pt"), device="cpu")


def test_predictor_handles_arrays_files_and_folders(recipe, tmp_path):
    """Apply a portable generator from memory or disk with consistent pixel order.

    Args:
        recipe (Config): Fixture containing one LR image.
        tmp_path (Path): Output directory.
    """
    from srgan import Predictor
    from srgan.models import Generator
    from srgan.utils.checkpoint import save_weights

    path = Path(tmp_path, "net.pt")
    save_weights(path, Generator(2, 8, 1))
    predictor = Predictor(path, device="cpu")
    source = Path(recipe.validation_dirs[0], "x2", "lr", "a.png")
    result = predictor(cv2.imread(str(source)))
    assert result.shape == (96, 96, 3)
    predictor.predict(source, Path(tmp_path, "one.png"))
    predictor.predict(source.parent, Path(tmp_path, "many"))
    for target in (Path(tmp_path, "one.png"), Path(tmp_path, "many", "a.png")):
        np.testing.assert_array_equal(cv2.imread(str(target)), result)


def test_command_line(recipe, tmp_path, monkeypatch, capsys):
    """Train, score and predict with the same portable weights through the CLI.

    Args:
        recipe (Config): Small training experiment.
        tmp_path (Path): Working directory.
        monkeypatch (pytest.MonkeyPatch): Test fixture isolating the default result paths.
        capsys (pytest.CaptureFixture): Text capture for metric reporting.
    """
    from dataclasses import asdict

    import yaml

    from srgan.cli import main

    monkeypatch.chdir(tmp_path)
    config = Path(tmp_path, "small.yaml")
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
        recipe (Config): Small CPU training configuration.
        tmp_path (Path): Temporary run root.
        workers (int): Number of subprocesses sampling training patches.
    """
    from srgan import train

    recipe = replace(recipe, workers=workers)
    two_epochs = replace(recipe, epochs=2)
    continuous = train(two_epochs, output=tmp_path, device="cpu")
    split = train(recipe, output=tmp_path, device="cpu")
    train(two_epochs, resume=Path(split, "last.pt"), device="cpu")
    expected = torch.load(Path(continuous, "last.pt"), weights_only=True)
    actual = torch.load(Path(split, "last.pt"), weights_only=True)
    torch.testing.assert_close(actual["states"], expected["states"], rtol=0, atol=0)
    assert actual["progress"] == expected["progress"]


def test_prediction_cannot_replace_input(recipe):
    """Protect a prediction source from in-place overwrites.

    Args:
        recipe (Config): Synthetic evaluation image pair.
    """
    from srgan import Predictor
    from srgan.models import Generator
    from srgan.utils.checkpoint import save_weights

    root = Path(recipe.validation_dirs[0], "x2")
    save_weights(Path(root, "net.pt"), Generator(2, 8, 1))
    predictor = Predictor(Path(root, "net.pt"), device="cpu")
    source = Path(root, "lr", "a.png")
    with pytest.raises(ValueError):
        predictor.predict(source, source)


def test_trainer_exports_ema_generator(recipe, tmp_path):
    """Validate and export the EMA generator when enabled.

    Args:
        recipe (Config): Small training configuration.
        tmp_path (Path): Temporary data root.
    """
    from srgan import train

    images = Path(tmp_path, "images")
    images.mkdir()
    image = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    assert cv2.imwrite(str(Path(images, "a.png")), image)
    assert cv2.imwrite(str(Path(images, "b.png")), image)
    config = replace(recipe, train_dir=str(images), batch_size=1, epochs=1, ema_decay=0.5, lr_milestones=())
    run = train(config, device="cpu", output=tmp_path)
    last = torch.load(Path(run, "last.pt"), weights_only=True)
    exported = torch.load(Path(run, "generator.pt"), weights_only=True)
    ema = {key.removeprefix("module."): value for key, value in last["states"]["ema"].items() if key.startswith("module.")}
    assert exported["parameters"].keys() == ema.keys()
    for key, value in exported["parameters"].items():
        torch.testing.assert_close(value, ema[key], rtol=0, atol=0)
    live = last["states"]["generator"]
    assert any(not torch.equal(value, live[key]) for key, value in exported["parameters"].items() if "weight" in key)


def test_predictor_fuses_batch_norm_without_drifting(recipe, tmp_path):
    """Keep Predictor outputs close after Conv and BatchNorm fusion.

    Args:
        recipe (Config): Fixture with a synthetic validation image.
        tmp_path (Path): Output weight directory.
    """
    from srgan import Predictor
    from srgan.models import Generator
    from srgan.utils.checkpoint import load_weights, save_weights
    from srgan.utils.image import read_image, to_bgr

    path = Path(tmp_path, "net.pt")
    save_weights(path, Generator(2, 8, 1))
    source = Path(recipe.validation_dirs[0], "x2", "lr", "a.png")
    fused = Predictor(path, device="cpu")(cv2.imread(str(source)))
    model = load_weights(path)
    with torch.inference_mode():
        raw = to_bgr(model(read_image(source).unsqueeze(0))[0])
    np.testing.assert_allclose(fused, raw, atol=1)


def test_predictor_batches_equal_sized_folder(tmp_path, monkeypatch):
    """Run equal-sized folder images as one prediction batch.

    Args:
        tmp_path (Path): Temporary input and output root.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from srgan import Predictor
    from srgan.models import Generator
    from srgan.utils.checkpoint import save_weights

    path = Path(tmp_path, "net.pt")
    save_weights(path, Generator(2, 8, 1))
    source = Path(tmp_path, "images")
    source.mkdir()
    image = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    assert cv2.imwrite(str(Path(source, "a.png")), image)
    assert cv2.imwrite(str(Path(source, "b.png")), image)
    output = Path(tmp_path, "out")
    predictor = Predictor(path, device="cpu")
    calls = []
    original = predictor._predict_batch

    def record(images):
        """Record batch sizes and delegate to the original method."""
        calls.append(len(images))
        return original(images)

    monkeypatch.setattr(predictor, "_predict_batch", record)
    predictor.predict(source, output)
    assert calls == [2]
    assert Path(output, "a.png").is_file()
    assert Path(output, "b.png").is_file()
