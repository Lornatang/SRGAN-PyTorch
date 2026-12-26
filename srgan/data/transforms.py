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
"""Random paired crops and rigid transforms for training."""

import random

from torch import Tensor


def augment(lr: Tensor, gt: Tensor, crop_size: int, scale: int) -> tuple[Tensor, Tensor]:
    """Apply the same crop, rotation and flips to both resolutions.

    Args:
        lr: Low-resolution batch.
        gt: Corresponding high-resolution batch.
        crop_size: Width and height of the ground truth crop.
        scale: Ratio of target to input resolution.

    Returns:
        Aligned low- and high-resolution batches.
    """
    size = crop_size // scale
    height, width = lr.shape[-2:]
    if crop_size % scale or size < 1 or size > min(height, width):
        raise ValueError("crop_size must fit the image and be divisible by scale")
    top, left = random.randint(0, height - size), random.randint(0, width - size)
    turns = random.randrange(4)
    axes = [axis for axis in (-2, -1) if random.random() > 0.5]

    def transform(image: Tensor, factor: int) -> Tensor:
        """Transform one resolution using the shared random choices.

        Args:
            image: Source batch.
            factor: Pixels per low-resolution pixel.

        Returns:
            The transformed crop.
        """
        crop = image[..., top * factor : (top + size) * factor, left * factor : (left + size) * factor]
        rotated = crop.rot90(turns, (-2, -1))
        return rotated.flip(axes) if axes else rotated

    return transform(lr, 1), transform(gt, scale)
