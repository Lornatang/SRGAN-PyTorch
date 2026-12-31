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
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from subprocess import check_output
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torch
import yaml
from torch import nn

from srgan import Predictor, evaluate, load_config, train
from srgan.config import Config, LossConfig
from srgan.engine.runtime import TrainingContext
from srgan.engine.trainer import Trainer
from srgan.models.networks import Generator
from srgan.utils.checkpoint import load_weights, save_weights
from srgan.utils.image import bgr_to_tensor, tensor_to_bgr

CPU = TrainingContext(torch.device("cpu"))


def make_srgan_config(sample_config: Config) -> Config:
    """Initialize an adversarial recipe from a synthetic SRResNet export.

    Args:
        sample_config (Config): Small generator and synthetic training snapshot.

    Returns:
        Config: Same-scale generator and the SRGAN-VGG54 objective.
    """
    path = Path(sample_config.data.train.dataset, "generator.pt")
    model = sample_config.model
    save_weights(path, Generator(model.scale, model.channels, model.blocks))
    return replace(sample_config, model=replace(model, stage="srgan", initial_weights=str(path)), loss=LossConfig(0, 1, 0.001))


def test_srresnet_uses_pixel_loss_only(sample_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid constructing VGG and the discriminator during pretraining.

    Args:
        sample_config (Config): Synthetic pretraining recipe.
        monkeypatch (pytest.MonkeyPatch): Rejects accidental auxiliary network construction.
    """
    fail = Mock(side_effect=AssertionError("Unexpected auxiliary network"))
    monkeypatch.setattr("srgan.engine.trainer.ContentLoss", fail)
    monkeypatch.setattr("srgan.engine.trainer.Discriminator", fail)
    trainer = Trainer(sample_config, CPU)
    losses = trainer.train_batch(torch.rand(1, 3, 48, 48), torch.rand(1, 3, 96, 96))
    assert set(losses) == {"pixel", "generator"}
    torch.testing.assert_close(losses["generator"], losses["pixel"])
    assert trainer.progress.generator_updates == 1 and trainer.progress.discriminator_updates == 0


def test_generator_update_preserves_discriminator_statistics(sample_config: Config) -> None:
    """Check the VGG54 objective and discriminator statistics during alternating updates.

    Args:
        sample_config (Config): Synthetic recipe with a small generator.
    """
    cfg = make_srgan_config(sample_config)
    trainer = Trainer(cfg, CPU, features=nn.AvgPool2d(2))
    expected = load_weights(Path(cfg.model.initial_weights))
    torch.testing.assert_close(trainer.generator.state_dict(), expected.state_dict())
    losses = trainer.train_batch(torch.rand(2, 3, 48, 48), torch.rand(2, 3, 96, 96))
    assert set(losses) == {"content", "adversarial", "generator", "discriminator"}
    torch.testing.assert_close(losses["generator"], losses["content"] + losses["adversarial"])
    counts = [layer.num_batches_tracked.item() for layer in trainer.discriminator.modules() if isinstance(layer, nn.BatchNorm2d)]
    assert set(counts) == {2}
    assert trainer.progress.generator_updates == trainer.progress.discriminator_updates == 1


def test_training_requires_initial_generator_for_fresh_srgan(sample_config: Config) -> None:
    """Fail before downloading weights or training data if the initialization is missing.

    Args:
        sample_config (Config): Base recipe for the two stages.
    """
    cfg = replace(sample_config, model=replace(sample_config.model, stage="srgan"), loss=LossConfig(0, 1, 0.001))
    with pytest.raises(ValueError, match="SRResNet"):
        train(cfg, device="cpu")
    with pytest.raises(ValueError, match="either"):
        train(cfg, device="cpu", resume="last.pt", initial_weights="generator.pt")


@pytest.mark.parametrize("field,value", [("scale", 4), ("channels", 16), ("blocks", 2)])
def test_initial_weights_require_matching_architecture(sample_config: Config, field: str, value: int) -> None:
    """Reject an initial generator whose construction differs from the recipe.

    Args:
        sample_config (Config): Base recipe matching the saved generator.
        field (str): Architecture setting to change.
        value (int): Valid but incompatible replacement.
    """
    recipe = make_srgan_config(sample_config)
    changed = replace(recipe.model, **{field: value})
    with pytest.raises(ValueError, match="architecture"):
        Trainer(replace(recipe, model=changed), CPU, features=nn.Identity())


def test_trainer_counts_only_successful_updates(sample_config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that a skipped optimizer step leaves update counters and EMA unchanged.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        monkeypatch (pytest.MonkeyPatch): Makes the gradient scaler skip the optimizer step.
    """
    trainer = Trainer(sample_config, CPU)
    monkeypatch.setattr(trainer.scaler, "step", lambda *args: None)
    trainer.train_batch(torch.randn(1, 3, 48, 48), torch.zeros(1, 3, 96, 96))
    assert trainer.progress.step == 1 and trainer.progress.generator_updates == 0
    assert not trainer.updated_optimizers and trainer.ema.n_averaged == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA fused Adam")
def test_trainer_skips_fused_adam_and_ema_on_overflow(sample_config: Config) -> None:
    """Check that a skipped fused step leaves both counters unchanged.

    Args:
        sample_config (Config): Small generator with an active moving average.
    """
    trainer = Trainer(sample_config, TrainingContext(torch.device("cuda")))
    parameter = next(trainer.generator.parameters())
    for factor in (float("inf"), 1.0, float("inf")):
        trainer._optimize(parameter.sum() * factor, trainer.generator_optimizer)
        trainer._update_training_state()
    assert trainer.progress.step == 3
    assert trainer.progress.generator_updates == trainer.ema.n_averaged.item() == 1


@pytest.mark.parametrize("stage", ["srresnet", "srgan"])
def test_training_resumes_from_epoch_checkpoint(sample_config: Config, tmp_path: Path, stage: str) -> None:
    """Check saved metrics and training state before and after resuming for one epoch.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Temporary directory for run outputs and checkpoints.
        stage (str): Training stage whose checkpoint is restored.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    cfg = make_srgan_config(sample_config) if stage == "srgan" else sample_config
    features = nn.AvgPool2d(2)
    fresh = replace(cfg, model=replace(cfg.model, initial_weights=None))
    run = train(fresh, device="cpu", output=tmp_path, features=features, initial_weights=cfg.model.initial_weights)
    first = torch.load(Path(run, "last.pt"), weights_only=True)
    assert set(first) == {"settings", "progress", "states", "rank_rng", "rows", "best"}
    assert set(first["best"]["psnr"]) == {"kind", "architecture", "parameters"}
    with pytest.raises(ValueError, match="standalone"):
        load_weights(Path(run, "last.pt"))
    assert first["settings"]["device_type"] == "cpu" and len(first["rank_rng"]) == 1
    assert first["progress"]["epoch"] == first["states"]["ema"]["n_averaged"] == 1
    assert first["states"]["generator_scheduler"]["last_epoch"] == 1
    assert first["states"]["generator_optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-5)
    assert Path(run, "discriminator.pt").exists() == (stage == "srgan")
    assert Path(run, "environment.json").is_file() and load_config(Path(run, "config.yaml")) == cfg
    metadata = json.loads(Path(run, "data.json").read_text())
    assert metadata == first["settings"]["dataset"]
    assert metadata["train"]["rows"] == 3 and set(metadata["benchmarks"]) == {"A", "B"}
    assert Path(run, "best_psnr.pt").read_bytes() == Path(run, "best.pt").read_bytes()
    with Path(run, "metrics.csv").open() as handle:
        row = next(csv.DictReader(handle))
    scores = evaluate(cfg, Path(run, "generator.pt"), device="cpu")
    events = EventAccumulator(str(Path(run, "tensorboard"))).Reload()
    for key in ("psnr", "ssim"):
        mean = (float(row[f"A/{key}"]) + float(row[f"B/{key}"])) / 2
        assert mean == float(row[key]) == first["progress"][key]
        assert events.Scalars(f"validation/{key}")[0].value == pytest.approx(float(row[key]))
        for name in ("A", "B"):
            logged = float(row[f"{name}/{key}"])
            assert events.Scalars(f"validation/{name}/{key}")[0].value == pytest.approx(logged)
            assert scores["datasets"][name][key] == pytest.approx(logged, abs=1e-4)
    extended = replace(fresh, train=replace(cfg.train, epochs=2))
    resumed = train(extended, resume=Path(run, "last.pt"), device="cpu", features=features)
    last = torch.load(Path(resumed, "last.pt"), weights_only=True)
    assert load_config(Path(run, "config.yaml")) == cfg
    events = [json.loads(line) for line in Path(run, "history.jsonl").read_text().splitlines()]
    assert [event["resume_epoch"] for event in events] == [0, 1]
    assert events[-1]["config"]["train"]["epochs"] == 2
    assert last["progress"]["epoch"] == last["progress"]["step"] == 2
    assert last["states"]["ema"]["n_averaged"] == last["states"]["generator_scheduler"]["last_epoch"] == 2
    if stage == "srgan":
        assert last["states"]["discriminator_scheduler"]["last_epoch"] == 2
        assert last["states"]["discriminator_optimizer"]["state"]
        assert last["states"]["discriminator_optimizer"]["param_groups"][0]["lr"] == pytest.approx(1e-5)
    assert last["progress"]["best_psnr"] == max(first["progress"]["psnr"], last["progress"]["psnr"])
    assert len(Path(run, "metrics.csv").read_text().splitlines()) == 3
    assert any(not torch.equal(value, first["states"]["generator"][name]) for name, value in last["states"]["generator"].items() if "weight" in name)


def test_invalid_resume_preserves_artifacts(sample_config: Config, tmp_path: Path) -> None:
    """Reject an already completed run before repairing or appending any files.

    Args:
        sample_config (Config): One-epoch training recipe.
        tmp_path (Path): Isolated experiment directory.
    """
    run = train(sample_config, output=tmp_path, device="cpu")
    checkpoint = Path(run, "last.pt")
    Path(run, "best.pt").unlink()
    Path(run, "metrics.csv").write_text("untouched")
    before = {file: file.read_bytes() for file in run.rglob("*") if file.is_file()}
    with pytest.raises(ValueError, match="epochs"):
        train(sample_config, resume=checkpoint, device="cpu")
    assert {file: file.read_bytes() for file in run.rglob("*") if file.is_file()} == before


def test_resume_repairs_interrupted_epoch(sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconcile derived files with the last durable checkpoint after an interrupted save.

    Args:
        sample_config (Config): Tiny one-epoch training recipe.
        tmp_path (Path): Isolated training output.
        monkeypatch (pytest.MonkeyPatch): Simulates a failed second checkpoint write.
    """
    run = train(sample_config, device="cpu", output=tmp_path)
    best = Path(run, "best.pt")
    original = load_weights(best).state_dict()
    path = Path(run, "last.pt")
    committed = path.read_bytes()
    extended = replace(sample_config, train=replace(sample_config.train, epochs=2))
    save = torch.save

    def fail_checkpoint(payload: dict, destination: Path) -> None:
        """Simulate a partial write only when saving the full training state.

        Args:
            payload (dict): Training checkpoint or portable network.
            destination (Path): Staged output file.
        """
        if "progress" in payload:
            destination.write_bytes(b"incomplete")
            raise OSError("disk full")
        save(payload, destination)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", fail_checkpoint)
        with pytest.raises(OSError, match="disk full"):
            train(extended, device="cpu", resume=path)
    assert path.read_bytes() == committed
    torch.testing.assert_close(load_weights(best).state_dict(), original, rtol=0, atol=0)
    csv_path = Path(run, "metrics.csv")
    assert len(csv_path.read_text().splitlines()) == 2
    assert torch.load(path, weights_only=True)["progress"]["epoch"] == 1
    best.unlink()
    csv_path.write_text("epoch\n2\n2\n")
    train(extended, device="cpu", resume=path)
    assert [row["epoch"] for row in csv.DictReader(csv_path.read_text().splitlines())] == ["1", "2"]
    assert best.read_bytes() == Path(run, "best_psnr.pt").read_bytes()


def test_resume_rejects_changed_extractor_or_snapshot(sample_config: Config, tmp_path: Path) -> None:
    """Check that a changed feature extractor or data snapshot prevents resume.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Temporary directory for run outputs and checkpoints.
    """
    cfg = make_srgan_config(sample_config)
    trainer = Trainer(cfg, CPU, features=nn.AvgPool2d(2), metadata={"sha256": "abc"})
    with ThreadPoolExecutor(max_workers=1) as executor:
        trainer._save_epoch_checkpoint(tmp_path, {"mean": {"psnr": 25, "ssim": 0.8}, "datasets": {}}, executor).result()
    for features, digest in [(nn.Identity(), "abc"), (nn.AvgPool2d(2), "different")]:
        with pytest.raises(ValueError, match="configuration"):
            Trainer(cfg, CPU, Path(tmp_path, "last.pt"), features=features, metadata={"sha256": digest})


def test_checkpoint_tracks_best_psnr_and_lpips(sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify that LPIPS selection keeps the lowest distance and tracks peak PSNR separately.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Temporary directory for run outputs and checkpoints.
        monkeypatch (pytest.MonkeyPatch): Bypasses LPIPS weight loading for synthetic scores.
    """
    monkeypatch.setattr("srgan.engine.trainer.load_lpips_model", lambda device: nn.Identity())
    cfg = replace(sample_config, evaluation=replace(sample_config.evaluation, selection_metric="lpips"))
    trainer = Trainer(cfg, CPU)
    with ThreadPoolExecutor(max_workers=1) as executor:
        for i, (psnr, distance) in enumerate([(25, 0.3), (27, 0.4), (23, 0.2)]):
            with torch.no_grad():
                trainer.eval_generator.output.bias.fill_(i)
            trainer._save_epoch_checkpoint(tmp_path, {"mean": {"psnr": psnr, "ssim": 0.8, "lpips": distance}, "datasets": {}}, executor).result()
    for name, value in (("best", 2), ("best_psnr", 1), ("best_lpips", 2)):
        assert load_weights(Path(tmp_path, f"{name}.pt")).output.bias.eq(value).all()


def test_evaluation_selects_benchmarks_and_averages_scores(sample_config: Config, tmp_path: Path) -> None:
    """Check dataset selection, saved predictions and equal weighting across benchmarks.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Temporary directory for weights and images.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, Generator(2, 8, 1))
    scores = evaluate(sample_config, path, device="cpu", output=Path(tmp_path, "images"))
    a, b = scores["datasets"].values()
    assert a["num_images"] == 1 and b["num_images"] == 2
    assert Path(tmp_path, "images", "B", "b.png").exists()
    for key in ("psnr", "ssim"):
        assert scores["mean"][key] == pytest.approx((a[key] + b[key]) / 2)
    assert evaluate(sample_config, path, device="cpu", datasets=["B"])["datasets"] == {"B": b}


@pytest.mark.parametrize("workers", [0, 1])
def test_resumed_training_matches_continuous_run(sample_config: Config, tmp_path: Path, workers: int) -> None:
    """Compare the final states and progress of resumed and uninterrupted runs.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Temporary directory for run outputs and checkpoints.
        workers (int): Initial worker count, changed after resuming the second run.
    """
    sample_config = replace(sample_config, data=replace(sample_config.data, workers=workers))
    two = replace(sample_config, train=replace(sample_config.train, epochs=2))
    continuous = train(two, output=tmp_path, device="cpu")
    split = train(sample_config, output=tmp_path, device="cpu")
    resumed = replace(two, data=replace(two.data, workers=1 - workers))
    train(resumed, resume=Path(split, "last.pt"), device="cpu")
    expected = torch.load(Path(continuous, "last.pt"), weights_only=True)
    actual = torch.load(Path(split, "last.pt"), weights_only=True)
    torch.testing.assert_close(actual["states"], expected["states"], rtol=0, atol=0)
    assert actual["progress"] == expected["progress"]


@pytest.mark.skipif(sys.platform != "linux" or not torch.distributed.is_gloo_available(), reason="Requires Linux with Gloo")
def test_distributed_training_restores_both_ranks(sample_config: Config, tmp_path: Path) -> None:
    """Exercise both DDP optimizers and an empty benchmark shard with two CPU ranks.

    Args:
        sample_config (Config): Three training samples and benchmarks of one and two pairs.
        tmp_path (Path): Directory for the recipe and shared run.
    """
    cfg = make_srgan_config(sample_config)
    path = Path(tmp_path, "recipe.yaml")
    path.write_text(yaml.safe_dump(asdict(cfg)))
    launch = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2", "--no-python"]
    script = (
        "import sys\n"
        "from torch import nn\n"
        "from srgan import train\n"
        "train(sys.argv[1], device='cpu', features=nn.AvgPool2d(2), resume=sys.argv[2] if len(sys.argv) > 2 else None)"
    )
    command = [*launch, sys.executable, "-c", script, str(path)]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    check_output(command, cwd=tmp_path, env=env, timeout=180)
    (run,) = Path(tmp_path, "results", "train", cfg.name).iterdir()
    checkpoint = Path(run, "last.pt")
    path.write_text(yaml.safe_dump(asdict(replace(cfg, train=replace(cfg.train, epochs=2)))))
    check_output([*command, str(checkpoint)], cwd=tmp_path, env=env, timeout=180)
    last = torch.load(checkpoint, weights_only=True)
    assert last["settings"]["world_size"] == len(last["rank_rng"]) == 2
    assert last["progress"]["generator_updates"] == last["progress"]["discriminator_updates"] == 2
    assert last["states"]["generator"].keys() == load_weights(Path(run, "generator.pt")).state_dict().keys()
    with Path(run, "metrics.csv").open() as handle:
        counts = [(int(row["A/num_images"]), int(row["B/num_images"])) for row in csv.DictReader(handle)]
        assert counts == [(1, 2), (1, 2)]


@pytest.mark.parametrize("buffers", [False, True])
def test_trainer_exports_ema_generator(sample_config: Config, tmp_path: Path, buffers: bool) -> None:
    """Verify that exported weights and batch normalization buffers match the EMA model.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Temporary directory for run outputs and checkpoints.
        buffers (bool): Whether to average the buffers along with the model parameters.
    """
    cfg = replace(
        sample_config,
        data=replace(sample_config.data, batch_size=1),
        train=replace(sample_config.train, ema_decay=0.5, ema_buffers=buffers),
    )
    run = train(cfg, device="cpu", output=tmp_path)
    states = torch.load(Path(run, "last.pt"), weights_only=True)["states"]
    exported = load_weights(Path(run, "generator.pt")).state_dict()
    for key, value in exported.items():
        torch.testing.assert_close(value, states["ema"]["module." + key], rtol=0, atol=0)
    assert any(not torch.equal(value, states["generator"][key]) for key, value in exported.items() if "weight" in key)
    assert torch.equal(exported["fusion.1.running_mean"], states["generator"]["fusion.1.running_mean"]) != buffers


def test_cli_import_does_not_load_torch() -> None:
    """Verify that importing the CLI leaves PyTorch unloaded."""
    result = check_output([sys.executable, "-c", "import sys; import srgan.cli; print('torch' in sys.modules)"], text=True)
    assert result.strip() == "False"


def test_cli_runs_training_evaluation_and_prediction(
    sample_config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise training, benchmark selection and tiled prediction through the CLI.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
        tmp_path (Path): Working directory for the recipe, runs and images.
        monkeypatch (pytest.MonkeyPatch): Changes the working directory for this test.
        capsys (pytest.CaptureFixture[str]): Captures the training log and evaluation JSON.
    """
    from srgan.cli import main

    monkeypatch.chdir(tmp_path)
    recipe_path = Path(tmp_path, "small.yaml")
    recipe_path.write_text(yaml.safe_dump(asdict(sample_config)))
    main(["train", "--config", str(recipe_path), "--device", "cpu"])
    log = capsys.readouterr().out
    assert "Epoch 1 A " in log and "Epoch 1 B " in log
    path = next(Path("results", "train", "srresnet-x2").glob("*/generator.pt"))
    main(["evaluate", "--config", str(recipe_path), "--weights", str(path), "--device", "cpu", "--datasets", "B"])
    scores = json.loads(capsys.readouterr().out)
    assert set(scores["datasets"]) == {"B"} and scores["datasets"]["B"]["num_images"] == 2
    assert cv2.imwrite("input.png", np.full((25, 37, 3), 127, np.uint8))
    main(["predict", "--input", "input.png", "--output", "out.png", "--weights", str(path), "--device", "cpu", "--tile-size", "16"])
    assert cv2.imread("out.png").shape == (50, 74, 3)


def test_prediction_clips_and_rounds_output_pixels(tmp_path: Path) -> None:
    """Map invalid RGB intensities and a half tone to exact BGR bytes.

    Args:
        tmp_path (Path): Temporary directory for the constant-output generator.
    """
    model = Generator(2, 8, 1)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor([-1.0, 0.5, 2.0]))
    path = Path(tmp_path, "net.pt")
    save_weights(path, model)
    image = Predictor(path, device="cpu")(np.zeros((8, 8, 3), np.uint8))
    np.testing.assert_array_equal(image, np.full((16, 16, 3), [255, 128, 0], np.uint8))


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_predictor_preserves_pixels_after_fusion_and_tiling(tmp_path: Path, scale: int) -> None:
    """Compare fused and tiled predictions with the original network to within one intensity level.

    Args:
        tmp_path (Path): Temporary directory for weights and images.
        scale (int): Upscaling factor under test.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, Generator(scale, 8, 1))
    image = np.random.default_rng(0).integers(0, 256, (39, 51, 3), dtype=np.uint8)
    source = Path(tmp_path, "input.png")
    assert cv2.imwrite(str(source), image)
    predictor = Predictor(path, device="cpu")
    assert predictor.dtype == torch.float32
    assert not any(isinstance(layer, nn.BatchNorm2d) for layer in predictor.model.modules())
    full = predictor(image)
    with torch.no_grad():
        reference = tensor_to_bgr(load_weights(path)(bgr_to_tensor(source).unsqueeze(0))[0])
    np.testing.assert_allclose(full, reference, atol=1)
    tiled = Predictor(path, device="cpu", tile_size=17)(image)
    np.testing.assert_allclose(tiled, full, atol=1)
    with pytest.raises(ValueError):
        predictor.predict(source, source)
    output = Path(tmp_path, "out.png")
    predictor.predict(source, output)
    np.testing.assert_array_equal(cv2.imread(str(output)), full)


def test_predictor_batches_mixed_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that folder prediction batches only images of the same size.

    Args:
        tmp_path (Path): Temporary directory for weights and images.
        monkeypatch (pytest.MonkeyPatch): Wraps the batch predictor to record input counts.
    """
    path = Path(tmp_path, "net.pt")
    save_weights(path, Generator(2, 8, 1))
    source = Path(tmp_path, "images")
    source.mkdir()
    for name, h in [("a", 32), ("b", 33), ("c", 32)]:
        assert cv2.imwrite(str(Path(source, f"{name}.png")), np.ones((h, 32, 3), np.uint8))
    predictor = Predictor(path, device="cpu", batch_size=3)
    predict_batch = Mock(wraps=predictor._predict_batch)
    monkeypatch.setattr(predictor, "_predict_batch", predict_batch)
    output = Path(tmp_path, "out")
    predictor.predict(source, output)
    assert [len(call.args[0]) for call in predict_batch.call_args_list] == [2, 1]
    assert len(list(output.glob("*.png"))) == 3


def test_small_model_overfits_one_pair(sample_config: Config) -> None:
    """Check that repeated updates on a single pair reduce reconstruction loss.

    Args:
        sample_config (Config): Base recipe with a small generator and synthetic data.
    """
    torch.manual_seed(7)
    cfg = replace(sample_config, optimizer=replace(sample_config.optimizer, lr=0.001))
    trainer = Trainer(cfg, CPU)
    lr = torch.rand(1, 3, 12, 12)
    gt = nn.functional.interpolate(lr, scale_factor=2, mode="bilinear")
    losses = [trainer.train_batch(lr, gt)["generator"].item() for _ in range(12)]
    assert losses[-1] < losses[0] * 0.6
