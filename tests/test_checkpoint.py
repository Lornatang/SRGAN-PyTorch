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
from torch import nn

from srgan.models.networks import Discriminator, Generator
from srgan.utils import files
from srgan.utils.checkpoint import TrainingProgress, load_checkpoint, load_weights, save_checkpoint, save_weights


@pytest.mark.parametrize("kind", ["generator", "discriminator"])
def test_weights_round_trip_both_model_types(tmp_path, kind):
    """Reconstruct the correct network from a standalone file.

    Args:
        tmp_path (Path): Temporary model directory.
        kind (str): Network role to export.
    """
    model = Generator(4, 8, 1) if kind == "generator" else Discriminator(4)
    model.eval()
    path = Path(tmp_path, "net.pt")
    alias = Path(tmp_path, "alias.pt")
    save_weights(path, model, copies=(alias,))
    assert alias.read_bytes() == path.read_bytes()
    assert set(torch.load(path, weights_only=True)) == {"kind", "architecture", "parameters"}
    with pytest.raises(ValueError, match="configuration"):
        load_checkpoint(path, {}, {})
    loaded = load_weights(path, kind)
    size = 8 if kind == "generator" else 96
    inputs = torch.rand(1, 3, size, size)
    torch.testing.assert_close(model(inputs), loaded(inputs))
    with pytest.raises(ValueError, match="generator"):
        load_weights(path, "discriminator" if kind == "generator" else "generator")


def test_checkpoint_restores_metrics_optimizer_and_rng(tmp_path):
    """Restore the best score even after a worse epoch and resume the same RNG streams.

    Args:
        tmp_path (Path): Temporary checkpoint directory.
    """
    model = nn.Linear(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    components = {"generator": model, "optimizer": opt}
    progress = TrainingProgress()
    assert progress.finish_epoch(31.0, 0.8) == ["psnr"]
    assert not progress.finish_epoch(29.0, 0.9)
    settings = {"scale": 4, "world_size": 1, "device_type": "cpu"}
    path = Path(tmp_path, "last.pt")
    executor = Mock()
    weights = model.weight.detach().clone()
    future = save_checkpoint(path, progress, components, settings, executor=executor)
    assert future is executor.submit.return_value and not path.exists()

    # Mutate the live state before letting the queued write proceed.
    sample = random.random(), torch.rand(2)
    progress.finish_epoch(32.0, 0.7)
    opt.param_groups[0]["lr"] = 1
    opt.step()
    write, *args = executor.submit.call_args.args
    write(*args)

    restored = load_checkpoint(path, components, settings)
    torch.testing.assert_close(model.weight, weights)
    assert opt.param_groups[0]["lr"] == 0.01 and opt.state[model.weight]["step"] == 1
    assert restored.epoch == 2 and not restored.finish_epoch(30.0, 0.85)
    assert (restored.best_psnr, restored.best_ssim) == (31.0, 0.9)
    assert random.random() == sample[0]
    torch.testing.assert_close(torch.rand(2), sample[1])
    for change in ({"scale": 8}, {"world_size": 2}, {"device_type": "cuda"}):
        with pytest.raises(ValueError, match="configuration"):
            load_checkpoint(path, components, settings | change)


def test_download_verifies_and_reuses_weights(tmp_path, monkeypatch):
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


def test_bad_checksum_keeps_destination_clean(tmp_path, monkeypatch):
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
