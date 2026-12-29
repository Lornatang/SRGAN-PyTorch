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
from functools import lru_cache
from importlib.resources import files
from io import BytesIO
from typing import TypedDict

import torch
from torch import nn
from torch.nn import functional as F

_CALIBRATION_SHA256 = "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76"


class EvaluationResult(TypedDict):
    """Report image counts and quality metrics for one generator.

    Attributes:
        datasets (dict[str, dict[str, float]]): Sample count and per-image score
            averages keyed by dataset name.
        mean (dict[str, float]): Equally weighted dataset means for each quality metric.
    """

    datasets: dict[str, dict[str, float]]
    mean: dict[str, float]


@lru_cache(maxsize=8)
def _build_gaussian_kernel(device: torch.device) -> torch.Tensor:
    """Build one axis of the separable 11 by 11 SSIM window.

    Args:
        device (torch.device): Device on which to reuse the double-precision kernel.

    Returns:
        torch.Tensor: A normalized Gaussian row with standard deviation 1.5.
    """
    offsets = torch.arange(-5, 6, dtype=torch.float64)
    weights = torch.exp(-offsets.square() / (2 * 1.5**2))
    return (weights / weights.sum()).to(device)


def compute_psnr_ssim(sr: torch.Tensor, gt: torch.Tensor, border: int, y_only: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Measure PSNR and SSIM after optional BT.601 luminance conversion.

    Args:
        sr (torch.Tensor): Predicted RGB images, NCHW in [0, 1].
        gt (torch.Tensor): Corresponding ground truth images.
        border (int): Pixels removed from each edge before evaluation.
        y_only (bool, optional): Evaluate luminance instead of the three RGB channels. Defaults to ``True``.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Two vectors of per-image PSNR and SSIM scores.

    Raises:
        ValueError: If the inputs are not matching NCHW RGB batches or the border
            is negative or leaves fewer than 11 pixels on either axis.
    """
    if sr.shape != gt.shape or sr.ndim != 4 or sr.size(1) != 3:
        raise ValueError("Expected matching batches of RGB images")
    if border < 0 or min(sr.shape[-2:]) < 2 * border + 11:
        raise ValueError("SSIM requires at least 11x11 pixels after cropping")
    if border:
        sr, gt = (image[..., border:-border, border:-border] for image in (sr, gt))
    if y_only:
        weights = sr.new_tensor([[65.481], [128.553], [24.966]])
        sr, gt = (((image.permute(0, 2, 3, 1) @ weights).permute(0, 3, 1, 2) + 16) / 255 for image in (sr, gt))
    mse = ((sr - gt).square() + 1e-8).mean((1, 2, 3))
    psnr = 10 * torch.log10(1 / mse)

    # Subtracting nearly equal second moments in float32 can produce SSIM above one on flat patches.
    x, y = (sr * 255).round().double(), (gt * 255).round().double()
    channels = x.size(1)
    horizontal = _build_gaussian_kernel(x.device).expand(channels, 1, 1, 11)
    vertical = horizontal.transpose(2, 3)

    # Smooth all five moments together with one horizontal and one vertical convolution.
    moments = torch.cat((x, y, x.square(), y.square(), x * y))
    rows = F.conv2d(moments, horizontal, groups=channels)
    del moments
    mx, my, xx, yy, xy = F.conv2d(rows, vertical, groups=channels).chunk(5)
    del rows
    vx = (xx - mx.square()).clamp_min(0)
    vy = (yy - my.square()).clamp_min(0)
    covariance = xy - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
    contrast = (2 * covariance + c2) / (vx + vy + c2)
    return psnr, (luminance * contrast).mean((1, 2, 3))


def load_lpips_model(device: torch.device) -> nn.Module:
    """Load the frozen SqueezeNet LPIPS metric with v0.1 calibration.

    Args:
        device (torch.device): Device on which to run the metric.

    Returns:
        nn.Module: Evaluation module that compares pairs of RGB batches in [-1, 1].

    Raises:
        ValueError: If the calibration file does not match the expected digest.
    """
    from lpips import LPIPS

    calibration = files("lpips").joinpath("weights", "v0.1", "squeeze.pth").read_bytes()
    if hashlib.sha256(calibration).hexdigest() != _CALIBRATION_SHA256:
        raise ValueError("Unexpected LPIPS calibration weights")
    # LPIPS 0.1.4 ships a pre-ZIP pickle. Deserialize only the exact, verified bytes above.
    weights = torch.load(BytesIO(calibration), map_location="cpu", weights_only=False)
    model = LPIPS(net="squeeze", pretrained=False, verbose=False)
    model.lins.load_state_dict({key.removeprefix("lin"): value for key, value in weights.items()})
    return model.eval().requires_grad_(False).to(device)
