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
import hashlib
import random
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from srgan import train
from srgan.config import Config
from srgan.engine.runtime import TrainingContext
from srgan.engine.trainer import Trainer
from srgan.models.networks import Discriminator, Generator
from srgan.utils import files
from srgan.utils.checkpoint import load_checkpoint, load_weights, save_weights


@pytest.mark.parametrize("kind", ["generator", "discriminator"])
def test_weights_round_trip_both_model_types(tmp_path: Path, kind: str) -> None:
    """Reconstruct the correct network from a standalone file.

    Args:
        tmp_path (Path): Temporary model directory.
        kind (str): Network role to export.
    """
    model = Generator(4, 8, 1) if kind == "generator" else Discriminator(4)
    model.eval()
    path = Path(tmp_path, "net.pt")
    save_weights(path, model)
    assert set(torch.load(path, weights_only=True)) == {"kind", "architecture", "parameters"}
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, {}, {}, rank=0)
    loaded = load_weights(path, kind)
    size = 8 if kind == "generator" else 96
    inputs = torch.rand(1, 3, size, size)
    torch.testing.assert_close(model(inputs), loaded(inputs))
    with pytest.raises(ValueError, match="generator"):
        load_weights(path, "discriminator" if kind == "generator" else "generator")


def test_checkpoint_freezes_state_before_async_write(tmp_path: Path, sample_config: Config) -> None:
    """Restore the committed epoch even if training advances before the writer starts.

    Args:
        tmp_path (Path): Temporary checkpoint directory.
        sample_config (Config): Small CPU training recipe.
    """
    trainer = Trainer(sample_config, TrainingContext(torch.device("cpu")))
    lr, gt = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 32, 32)
    trainer.train_batch(lr, gt)
    weights = trainer.generator.output.weight.detach().clone()
    path = Path(tmp_path, "last.pt")
    executor = Mock()
    metrics = {"mean": {"psnr": 31.0, "ssim": 0.8}, "datasets": {}}
    future = trainer._save_epoch_checkpoint(tmp_path, metrics, executor)
    assert future is executor.submit.return_value and not path.exists()

    sample = random.random(), torch.rand(2)
    trainer.train_batch(lr, gt)
    assert trainer.progress.step == 2
    write, *args = executor.submit.call_args.args
    write(*args)

    restored = Trainer(sample_config, TrainingContext(torch.device("cpu")), resume=path)
    weight = restored.generator.output.weight
    torch.testing.assert_close(weight, weights)
    assert restored.generator_optimizer.state[weight]["step"] == 1
    assert restored.progress.step == restored.progress.epoch == len(restored.records.rows) == 1
    assert restored.progress.best_psnr == restored.records.rows[0]["psnr"] == 31.0
    assert random.random() == sample[0]
    torch.testing.assert_close(torch.rand(2), sample[1])


def test_checkpoint_rejects_inconsistent_history(sample_config: Config, tmp_path: Path) -> None:
    """Reject inconsistent epoch records before restoring model parameters.

    Args:
        sample_config (Config): One-epoch training recipe.
        tmp_path (Path): Temporary directory for a completed run.
    """
    path = Path(train(sample_config, output=tmp_path, device="cpu"), "last.pt")
    snapshot = torch.load(path, weights_only=True)
    settings = snapshot["settings"]
    components = Trainer(sample_config, TrainingContext(torch.device("cpu"))).components
    for change in ({"world_size": 2}, {"device_type": "cuda"}):
        with pytest.raises(ValueError, match="configuration"):
            load_checkpoint(path, components, settings | change, rank=0)

    for change in ({"rows": []}, {"rows": snapshot["rows"] * 2}, {"best": {}}):
        torch.save(snapshot | change, path)
        with pytest.raises(ValueError, match="configuration"):
            load_checkpoint(path, components, settings, rank=0)


def test_download_verifies_and_reuses_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a verified copy usable when the upstream file disappears.

    Args:
        tmp_path (Path): Isolated artifact root.
        monkeypatch (pytest.MonkeyPatch): Fixture redirecting release requests to local files.
    """
    name = "srgan-x4.pt"
    payload = b"test weight bytes"
    source = Path(tmp_path, name)
    source.write_bytes(payload)
    monkeypatch.setattr(files, "RELEASE_URL", tmp_path.as_uri())
    monkeypatch.setitem(files.CHECKSUMS, name, hashlib.sha256(payload).hexdigest())
    monkeypatch.chdir(tmp_path)
    target = files.download_weights("srgan-x4")
    assert target.read_bytes() == payload
    source.unlink()
    assert files.download_weights("srgan-x4") == target


def test_bad_checksum_keeps_destination_clean(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never publish bytes that fail the embedded release manifest.

    Args:
        tmp_path (Path): Local release and destination.
        monkeypatch (pytest.MonkeyPatch): Fixture redirecting requests to the local release.
    """
    monkeypatch.setattr(files, "RELEASE_URL", tmp_path.as_uri())
    monkeypatch.chdir(tmp_path)
    Path(tmp_path, "srgan-x2.pt").write_bytes(b"truncated model")
    with pytest.raises(ValueError, match="Checksum"):
        files.download_weights("srgan-x2")
    assert not Path(tmp_path, "results", "pretrained_models", "srgan-x2.pt").exists()
