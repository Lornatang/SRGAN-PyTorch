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

from srgan import download
from srgan.models import Discriminator, Generator
from srgan.utils.checkpoint import Progress, load_weights, restore_checkpoint, save_checkpoint, save_weights


@pytest.mark.parametrize("kind", ["generator", "discriminator"])
def test_portable_weights(tmp_path, kind):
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
    loaded = load_weights(path, kind)
    size = 8 if kind == "generator" else 96
    inputs = torch.rand(1, 3, size, size)
    torch.testing.assert_close(model(inputs), loaded(inputs))
    with pytest.raises(ValueError, match="generator"):
        load_weights(path, "discriminator" if kind == "generator" else "generator")


def test_resume_retains_best_optimizer_and_random_stream(tmp_path):
    """Restore the best score even after a worse epoch and resume the same RNG streams.

    Args:
        tmp_path (Path): Temporary checkpoint directory.
    """
    model = nn.Linear(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    components = {"generator": model, "optimizer": opt}
    progress = Progress()
    assert progress.record(31.0, 0.8)
    assert not progress.record(29.0, 0.9)
    path = Path(tmp_path, "last.pt")
    save_checkpoint(path, progress, components, {"scale": 4})
    sample = random.random(), torch.rand(2)
    opt.param_groups[0]["lr"] = 1
    restored = restore_checkpoint(path, components, {"scale": 4})
    assert opt.param_groups[0]["lr"] == 0.01
    assert restored.epoch == 2 and not restored.record(30.0, 0.85)
    assert (restored.best_psnr, restored.best_ssim) == (31.0, 0.9)
    assert random.random() == sample[0]
    torch.testing.assert_close(torch.rand(2), sample[1])
    with pytest.raises(ValueError):
        restore_checkpoint(path, components, {"scale": 8})
    with pytest.raises(ValueError):
        restore_checkpoint(path, components, {"scale": 4, "world_size": 2})


def test_pending_save_keeps_epoch_boundary(tmp_path):
    """Ensure queued checkpoints own their model, optimizer and progress values.

    Args:
        tmp_path (Path): Destination for the delayed checkpoint.
    """
    model = nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    weights = model.weight.detach().clone()
    progress = Progress(epoch=1)
    executor = Mock()
    path = Path(tmp_path, "last.pt")
    future = save_checkpoint(path, progress, {"model": model, "optimizer": optimizer}, {}, executor=executor)
    assert future is executor.submit.return_value and not path.exists()
    progress.epoch += 1
    optimizer.step()
    write, target, payload = executor.submit.call_args.args
    write(target, payload)
    saved = torch.load(path, weights_only=True)
    assert saved["progress"]["epoch"] == 1
    torch.testing.assert_close(saved["states"]["model"]["weight"], weights)
    assert saved["states"]["optimizer"]["state"][0]["step"] == 1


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
    monkeypatch.setattr(download, "RELEASE_URL", tmp_path.as_uri())
    monkeypatch.setitem(download.CHECKSUMS, name, hashlib.sha256(payload).hexdigest())
    monkeypatch.chdir(tmp_path)
    target = download.download_weights("srgan-x4")
    assert target.read_bytes() == payload
    source.unlink()
    assert download.download_weights("srgan-x4") == target


def test_bad_checksum_keeps_destination_clean(tmp_path, monkeypatch):
    """Never publish bytes that fail the embedded release manifest.

    Args:
        tmp_path (Path): Local release and destination.
        monkeypatch (pytest.MonkeyPatch): Fixture redirecting requests to the local release.
    """
    monkeypatch.setattr(download, "RELEASE_URL", tmp_path.as_uri())
    monkeypatch.chdir(tmp_path)
    Path(tmp_path, "srgan-x2.pt").write_bytes(b"truncated model")
    with pytest.raises(ValueError, match="Checksum"):
        download.download_weights("srgan-x2")
    assert not Path(tmp_path, "results", "pretrained_models", "srgan-x2.pt").exists()
