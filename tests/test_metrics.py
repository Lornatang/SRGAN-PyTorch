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
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from srgan.metrics.quality import compute_psnr_ssim, load_lpips_model


def test_image_metrics_preserve_per_image_scores_and_negative_ssim() -> None:
    """Distinguish identical and inverted checkerboards in one batch."""
    tiles = torch.arange(64) // 4
    gt = ((tiles[:, None] + tiles) % 2).float().expand(2, 3, 64, 64).contiguous()
    sr = gt.clone()
    sr[0] = 1 - gt[0]
    psnr, ssim = compute_psnr_ssim(sr, gt, border=4, y_only=False)
    assert psnr.tolist() == pytest.approx([0.0, 80.0], abs=1e-4)
    assert ssim[0] < -0.9 and ssim[1] > 0.99


@pytest.mark.parametrize("y_only", [True, False])
def test_ssim_matches_luminance_term_on_constant_images(y_only: bool) -> None:
    """Check the analytic SSIM of two uniform images across the full intensity range.

    Args:
        y_only (bool): Whether to quantize BT.601 luminance or the original channels.
    """
    levels = torch.arange(1, 256, dtype=torch.float32).view(-1, 1, 1, 1)
    sr = levels.expand(-1, 3, 16, 16)
    _, ssim = compute_psnr_ssim(sr / 255, (sr - 1) / 255, border=0, y_only=y_only)
    x = levels.flatten().double()
    y = x - 1
    if y_only:
        x, y = (torch.round(16 + v * 219 / 255) for v in (x, y))
    c1 = (0.01 * 255) ** 2
    expected = (2 * x * y + c1) / (x.square() + y.square() + c1)
    torch.testing.assert_close(ssim.double(), expected, atol=1e-7, rtol=0)


def test_psnr_excludes_border_and_uses_bt601() -> None:
    """Check BT.601 red-channel contribution and border exclusion."""
    gt = torch.zeros(1, 3, 32, 32)
    sr = gt.clone()
    sr[:, 0] = 1
    sr[:, :, :4] = 1
    psnr, _ = compute_psnr_ssim(sr, gt, border=4, y_only=True)
    assert psnr.item() == pytest.approx(-20 * np.log10(65.481 / 255), abs=1e-5)


def test_lpips_loads_verified_calibration_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the packaged calibration with a local SqueezeNet trunk.

    Args:
        monkeypatch (pytest.MonkeyPatch): Replace the network download with an untrained backbone.
    """
    from torchvision.models import squeezenet1_1

    monkeypatch.setattr("lpips.pretrained_networks.tv.squeezenet1_1", Mock(return_value=squeezenet1_1(weights=None)))
    model = load_lpips_model(torch.device("cpu"))
    image = torch.rand(1, 3, 64, 64)
    assert model(image, image).item() == 0
    assert model(image, -image).item() > 0
    assert not any(parameter.requires_grad for parameter in model.parameters())
