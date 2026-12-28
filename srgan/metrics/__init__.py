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
from functools import lru_cache

import torch
from torch import Tensor
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _gaussian_kernel() -> Tensor:
    """Build one axis of the separable 11 by 11 SSIM window.

    Returns:
        Tensor: A normalized Gaussian row with standard deviation 1.5.
    """
    offsets = torch.arange(-5, 6, dtype=torch.float64)
    weights = torch.exp(-offsets.square() / (2 * 1.5**2))
    return weights / weights.sum()


def _ssim(x: Tensor, y: Tensor) -> Tensor:
    """Measure structural similarity using quantized pixel intensities.

    Args:
        x (Tensor): Predicted image batch in [0, 1].
        y (Tensor): Target image batch in [0, 1].

    Returns:
        Tensor: One SSIM score per image, including negative correlations.
    """
    # Subtracting nearly equal second moments in float32 can produce SSIM above one on flat patches.
    x, y = (x * 255).round().double(), (y * 255).round().double()
    channels = x.size(1)
    horizontal = _gaussian_kernel().to(x).expand(channels, 1, 1, 11)
    vertical = horizontal.transpose(2, 3)

    def smooth(value: Tensor) -> Tensor:
        """Compute local means independently for each channel.

        Args:
            value (Tensor): Per-pixel intensity or product.

        Returns:
            Tensor: Gaussian-weighted means over valid windows.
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


def image_quality(sr: Tensor, gt: Tensor, border: int, y_only: bool = True) -> tuple[Tensor, Tensor]:
    """Measure PSNR and SSIM after optional BT.601 luminance conversion.

    Args:
        sr (Tensor): Predicted RGB images, NCHW in [0, 1].
        gt (Tensor): Corresponding ground truth images.
        border (int): Pixels removed from each edge before evaluation.
        y_only (bool, optional): Evaluate luminance instead of the three RGB channels. Defaults to ``True``.

    Returns:
        tuple[Tensor, Tensor]: Two vectors of per-image PSNR and SSIM scores.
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
