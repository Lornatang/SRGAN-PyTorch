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
import pytest
import torch
from torch import nn


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_generator_resolution_and_range(scale):
    """Upscale non-square images without leaving the normalized RGB range.

    Args:
        scale (int): Magnification to exercise.
    """
    from srgan.models import Generator

    model = Generator(scale, channels=8, blocks=2).eval()
    output = model(torch.rand(1, 3, 7, 9))
    assert output.shape == (1, 3, 7 * scale, 9 * scale)
    assert output.min() >= 0 and output.max() <= 1


def test_discriminator_scores_each_crop():
    """Produce a single logit per 96-pixel training crop."""
    from srgan.models import Discriminator

    net = Discriminator(channels=4)
    assert net(torch.rand(2, 3, 96, 96)).shape == (2, 1)


def test_content_loss_backpropagates_only_to_generated_pixels():
    """Keep the feature extractor frozen while training the generator."""
    from srgan.losses import ContentLoss

    features = nn.Conv2d(3, 4, 1)
    loss = ContentLoss(features)
    sr = torch.rand(1, 3, 8, 8, requires_grad=True)
    loss(sr, torch.zeros_like(sr)).backward()
    assert sr.grad is not None and sr.grad.abs().sum() > 0
    assert not features.weight.requires_grad and features.weight.grad is None


def test_content_loss_slices_before_final_relu(monkeypatch):
    """Use VGG19 features up to conv5_4 before ReLU.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from srgan.losses import content_loss as module

    class FakeVGG(nn.Module):
        """Minimal VGG container with 38 candidate feature layers."""

        def __init__(self):
            """Create identity layers for slice verification."""
            super().__init__()
            self.features = nn.Sequential(*(nn.Identity() for _ in range(38)))

    monkeypatch.setattr(module, "vgg19", lambda weights=None: FakeVGG())
    assert len(module.ContentLoss().features) == 35
