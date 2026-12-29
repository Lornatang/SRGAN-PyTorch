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
import random
from functools import lru_cache

import cv2
import numpy as np
import torch


def crop_patch(image: np.ndarray, size: int | None = None) -> np.ndarray:
    """Extract a random training patch or a deterministic validation crop.

    Args:
        image (np.ndarray): Decoded uint8 BGR image in HWC layout.
        size (int | None, optional): Training patch side in pixels. Omit for a
            centered validation patch divisible by eight and bounded to 64–256 pixels.

    Returns:
        np.ndarray: Square BGR crop with replicated edge padding as needed.
            Training crops also receive random quarter turns and horizontal flips.
    """
    height, width = image.shape[:2]
    side = size if size is not None else max(64, min(256, min(height, width) // 8 * 8))
    if min(height, width) < side:
        image = cv2.copyMakeBorder(image, 0, max(0, side - height), 0, max(0, side - width), cv2.BORDER_REPLICATE)
    if size is None:
        top, left = ((length - side) // 2 for length in image.shape[:2])
        return image[top : top + side, left : left + side]
    top = random.randint(0, image.shape[0] - side)
    left = random.randint(0, image.shape[1] - side)
    patch = np.rot90(image[top : top + side, left : left + side], random.randrange(4))
    return np.fliplr(patch) if random.random() < 0.5 else patch


@lru_cache(maxsize=None)
def _resize_kernel(length: int, scale: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache antialias weights and reflected indices for one axis.

    Args:
        length (int): Input length along one axis.
        scale (int): Integer reduction factor.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Normalized weights and reflected sample indices.
    """
    offsets = torch.arange(-2 * scale, 2 * scale)
    distance = (offsets.float() + 0.5).abs() / scale
    near = 1.5 * distance**3 - 2.5 * distance**2 + 1
    far = -0.5 * distance**3 + 2.5 * distance**2 - 4 * distance + 2
    weights = torch.where(distance <= 1, near, far)
    weights = weights / weights.sum()
    centers = torch.arange(scale // 2, length, scale)
    indices = (centers[:, None] + offsets) % (2 * length)
    indices = torch.minimum(indices, 2 * length - 1 - indices)
    return weights, indices


def downsample(image: torch.Tensor, scale: int) -> torch.Tensor:
    """Generate a low-resolution input with antialiased bicubic filtering.

    Args:
        image (torch.Tensor): Normalized CHW image decoded by the dataset.
        scale (int): Magnification of 2, 4 or 8.

    Returns:
        torch.Tensor: Low-resolution image clipped to [0, 1] after both filter passes.

    Raises:
        ValueError: If the factor is unsupported or does not divide both spatial dimensions.
    """
    if scale not in (2, 4, 8) or any(side % scale for side in image.shape[-2:]):
        raise ValueError("Training image dimensions must be divisible by scale (2, 4 or 8)")
    # Filtering the last axis after each transpose restores the original axis order.
    for _ in range(2):
        image = image.transpose(-2, -1)
        weights, indices = _resize_kernel(image.size(-1), scale)
        image = image[..., indices.to(image.device)] @ weights.to(image)
    return image.clamp_(0, 1)
