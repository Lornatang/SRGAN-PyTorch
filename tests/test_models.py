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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from srgan.losses.content_loss import ContentLoss
from srgan.metrics.quality import load_lpips_model
from srgan.models.networks import Discriminator, Generator


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_generator_upscales_by_requested_factor(scale):
    """Check non-square outputs and the upsampling keys used by published weights.

    Args:
        scale (int): Magnification to exercise.
    """
    model = Generator(scale, channels=8, blocks=2).eval()
    keys = {key for key in model.state_dict() if key.startswith("upsample.")}
    assert keys == {f"upsample.{i}.{key}" for i in range(scale.bit_length() - 1) for key in ("0.weight", "0.bias", "2.weight")}
    output = model(torch.rand(1, 3, 7, 9))
    assert output.shape == (1, 3, 7 * scale, 9 * scale)
    assert torch.isfinite(output).all()


def test_discriminator_scores_each_crop():
    """Produce a single logit per 96-pixel training crop."""
    net = Discriminator(channels=4).eval()
    real, fake = torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)
    assert net(real).shape == (2, 1)
    torch.testing.assert_close(net(real, fake), torch.cat((net(real), net(fake))))


def test_content_loss_backpropagates_only_to_generated_pixels():
    """Keep the feature extractor frozen while training the generator."""
    features = nn.Conv2d(3, 4, 1)
    loss = ContentLoss(features)
    assert dict(loss.named_buffers()).keys() == {"mean", "std"}
    assert not {"mean", "std"}.intersection(loss.state_dict())
    torch.testing.assert_close(loss.mean.flatten(), torch.tensor([0.485, 0.456, 0.406]))
    torch.testing.assert_close(loss.std.flatten(), torch.tensor([0.229, 0.224, 0.225]))
    sr = torch.rand(1, 3, 8, 8, requires_grad=True)
    loss(sr, torch.zeros_like(sr)).backward()
    assert sr.grad is not None and sr.grad.abs().sum() > 0
    assert not features.weight.requires_grad and features.weight.grad is None


def test_content_loss_includes_final_relu(monkeypatch):
    """Use VGG19 activations through relu5_4 before the last pooling layer.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    features = nn.Sequential(*(nn.Identity() for _ in range(38)))
    monkeypatch.setattr("srgan.losses.content_loss.vgg19", Mock(return_value=SimpleNamespace(features=features)))
    assert len(ContentLoss().features) == 36


def test_content_loss_normalizes_rgb_and_scales_feature_distance():
    """Check RGB normalization and the squared VGG scaling with a known channel."""
    feature = nn.Conv2d(3, 1, 1, bias=False)
    with torch.no_grad():
        feature.weight.copy_(torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1))
    loss = ContentLoss(feature)
    red = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
    assert loss(red, torch.zeros_like(red)).item() == pytest.approx((1 / (0.229 * 12.75)) ** 2)


def test_generator_preserves_gradients_outside_rgb_range():
    """Check that reconstruction gradients correct predictions outside [0, 1]."""
    model = Generator(2, 4, 1)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.copy_(torch.tensor([-2.0, 0.5, 3.0]))
    sr = model(torch.rand(1, 3, 12, 12))
    (sr - 0.5).square().mean().backward()
    assert model.output.bias.grad[0] < 0 and model.output.bias.grad[2] > 0


def test_discriminator_accepts_non_default_patch():
    """Check larger patches and preserve the original classifier scores for 96-pixel crops."""
    net = Discriminator(4).eval()
    large = torch.zeros(2, 3, 128, 128)
    x = torch.rand(1, 3, 96, 96)
    torch.testing.assert_close(net(x, large), torch.cat((net(x), net(large))))
    pool_call = Mock(return_value=None)
    net.pool.register_forward_hook(pool_call)
    torch.testing.assert_close(net(x), net.classifier(net.features(x).flatten(1)), rtol=0, atol=0)
    pool_call.assert_not_called()


def test_lpips_loads_verified_calibration_offline(monkeypatch):
    """Exercise the packaged calibration with a local SqueezeNet trunk.

    Args:
        monkeypatch: Replace the network download with an untrained backbone.
    """
    from torchvision.models import squeezenet1_1

    monkeypatch.setattr("lpips.pretrained_networks.tv.squeezenet1_1", Mock(return_value=squeezenet1_1(weights=None)))
    model = load_lpips_model(torch.device("cpu"))
    image = torch.rand(1, 3, 64, 64)
    assert model(image, image).item() == 0
    assert model(image, -image).item() > 0
    assert not any(parameter.requires_grad for parameter in model.parameters())
