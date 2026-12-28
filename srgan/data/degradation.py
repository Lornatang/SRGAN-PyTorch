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


@lru_cache(maxsize=None)
def _resize_kernel(length: int, scale: int) -> tuple[Tensor, Tensor]:
    """Cache antialias weights and reflected indices for one axis.

    Args:
        length (int): Input length along one axis.
        scale (int): Integer reduction factor.

    Returns:
        tuple[Tensor, Tensor]: Normalized weights and reflected sample indices.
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


def _resize_axis(image: Tensor, scale: int) -> Tensor:
    """Reduce the last axis with a normalized Keys cubic kernel.

    Args:
        image (Tensor): Float tensor with the axis to resize last.
        scale (int): Integer reduction factor.

    Returns:
        Tensor: Image with its last dimension reduced by the given factor.
    """
    length = image.size(-1)
    weights, indices = _resize_kernel(length, scale)
    if weights.device != image.device or weights.dtype != image.dtype:
        weights = weights.to(image.device, image.dtype)
        indices = indices.to(image.device)
    return image[..., indices] @ weights


def downsample(image: Tensor, scale: int) -> Tensor:
    """Generate a low-resolution input on the CPU.

    Args:
        image (Tensor): Normalized CHW image decoded by the dataset.
        scale (int): Magnification of 2, 4 or 8.

    Returns:
        Tensor: Antialiased low-resolution image clipped to the normalized RGB range.
    """
    if scale not in (2, 4, 8) or any(side % scale for side in image.shape[-2:]):
        raise ValueError("Training image dimensions must be divisible by scale (2, 4 or 8)")
    vertical = _resize_axis(image.transpose(-2, -1), scale)
    return _resize_axis(vertical.transpose(-2, -1), scale).clamp_(0, 1)
