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
"""Test portable weights and a complete training round trip."""

import random

import pytest
import torch

from srgan.models import Discriminator, Generator


@pytest.mark.parametrize("kind", ["generator", "discriminator"])
def test_portable_weights(tmp_path, kind):
    """Reconstruct the correct network from a standalone file.

    Args:
        tmp_path: Temporary model directory.
        kind: Network role to export.
    """
    from srgan.utils.checkpoint import load_weights, save_weights

    model = Generator(4, 8, 1) if kind == "generator" else Discriminator(4)
    model.eval()
    path = tmp_path / "net.pt"
    save_weights(path, model)
    loaded = load_weights(path, kind)
    size = 8 if kind == "generator" else 96
    inputs = torch.rand(1, 3, size, size)
    torch.testing.assert_close(model(inputs), loaded(inputs))
    with pytest.raises(ValueError, match="generator"):
        load_weights(path, "discriminator" if kind == "generator" else "generator")


def test_resume_retains_best_optimizer_and_random_stream(tmp_path):
    """Restore the best score even after a worse epoch and resume the same RNG streams.

    Args:
        tmp_path: Temporary checkpoint directory.
    """
    from srgan.utils.checkpoint import Progress, restore_checkpoint, save_checkpoint

    model = torch.nn.Linear(2, 1)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    model(torch.ones(1, 2)).sum().backward()
    opt.step()
    components = {"generator": model, "optimizer": opt}
    progress = Progress()
    assert progress.record(31.0, 0.8)
    assert not progress.record(29.0, 0.9)
    path = tmp_path / "last.pt"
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
