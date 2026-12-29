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

import torch
from torch import nn
from torch.nn import functional as F

# The LPIPS 0.1.4 distribution bundles the v0.1 SqueezeNet calibration in pre-zip PyTorch format.
_CALIBRATION_SHA256 = "4a5350f23600cb79923ce65bb07cbf57dca461329894153e05a1346bd531cf76"


@lru_cache(maxsize=1)
def _gaussian_kernel() -> torch.Tensor:
    """Build one axis of the separable 11 by 11 SSIM window.

    Returns:
        torch.Tensor: A normalized Gaussian row with standard deviation 1.5.
    """
    offsets = torch.arange(-5, 6, dtype=torch.float64)
    weights = torch.exp(-offsets.square() / (2 * 1.5**2))
    return weights / weights.sum()


def _ssim(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Measure structural similarity using quantized pixel intensities.

    Args:
        x (torch.Tensor): Predicted image batch in [0, 1].
        y (torch.Tensor): Target image batch in [0, 1].

    Returns:
        torch.Tensor: One SSIM score per image, including negative correlations.
    """
    # Subtracting nearly equal second moments in float32 can produce SSIM above one on flat patches.
    x, y = (x * 255).round().double(), (y * 255).round().double()
    channels = x.size(1)
    horizontal = _gaussian_kernel().to(x).expand(channels, 1, 1, 11)
    vertical = horizontal.transpose(2, 3)

    def smooth(value: torch.Tensor) -> torch.Tensor:
        """Compute local means independently for each channel.

        Args:
            value (torch.Tensor): Per-pixel intensity or product.

        Returns:
            torch.Tensor: Gaussian-weighted means over valid windows.
        """
        rows = F.conv2d(value, horizontal, groups=channels)
        return F.conv2d(rows, vertical, groups=channels)

    mx, my = smooth(x), smooth(y)
    vx = (smooth(x * x) - mx.square()).clamp_min(0)
    vy = (smooth(y * y) - my.square()).clamp_min(0)
    covariance = smooth(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    luminance = (2 * mx * my + c1) / (mx.square() + my.square() + c1)
    contrast = (2 * covariance + c2) / (vx + vy + c2)
    return (luminance * contrast).mean((1, 2, 3))


def image_quality(sr: torch.Tensor, gt: torch.Tensor, border: int, y_only: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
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
    return 10 * torch.log10(1 / mse), _ssim(sr, gt)


def load_lpips(device: torch.device) -> nn.Module:
    """Load the frozen SqueezeNet LPIPS metric with v0.1 calibration.

    Only the bundled calibration file is loaded with the legacy PyTorch
    loader, after its SHA-256 digest has been verified.

    Args:
        device (torch.device): Device on which to run the metric.

    Returns:
        nn.Module: Evaluation module that compares pairs of RGB batches in [-1, 1].

    Raises:
        ValueError: If the calibration file does not match the expected digest.
    """
    from lpips import LPIPS

    data = files("lpips").joinpath("weights", "v0.1", "squeeze.pth").read_bytes()
    if hashlib.sha256(data).hexdigest() != _CALIBRATION_SHA256:
        raise ValueError("Unexpected LPIPS calibration weights")
    metric = LPIPS(net="squeeze", pretrained=False, verbose=False)
    weights = torch.load(BytesIO(data), map_location="cpu", weights_only=False)
    for index, layer in enumerate(metric.lins):
        layer.load_state_dict({"model.1.weight": weights[f"lin{index}.model.1.weight"]})
    return metric.eval().requires_grad_(False).to(device)
