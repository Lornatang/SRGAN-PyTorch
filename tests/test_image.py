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

import numpy as np
import pytest
import torch

from srgan.utils.image import bgr_to_tensor, bicubic_downsample, random_crop, tensor_to_bgr


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_bicubic_downsample_matches_individual_images(scale: int) -> None:
    """Check that batched filtering leaves each image independent.

    Args:
        scale (int): Reduction factor for each image.
    """
    gt = torch.rand(2, 3, 96, 96)
    lr = bicubic_downsample(gt, scale)
    assert lr.shape == (2, 3, 96 // scale, 96 // scale)
    torch.testing.assert_close(lr, torch.stack([bicubic_downsample(image, scale) for image in gt]))


def test_training_crop_preserves_original_orientation() -> None:
    """Use a full-size asymmetric crop to detect an unrequested flip or turn."""
    image = np.arange(96 * 96 * 3, dtype=np.uint8).reshape(96, 96, 3)
    np.testing.assert_array_equal(random_crop(image, 96, rng=random.Random(0)), image)


def test_image_conversion_preserves_padded_pixels_and_rounds_rgb() -> None:
    """Check edge padding, channel order and rounding to 8-bit pixels."""
    patch = random_crop(np.full((1, 19, 3), [0, 127, 255], np.uint8), 64, rng=random.Random(0))
    assert patch.dtype == np.uint8
    rgb = torch.tensor([1.0, 127 / 255, 0.0]).view(3, 1, 1)
    torch.testing.assert_close(bgr_to_tensor(patch), rgb.expand(3, 64, 64))
    np.testing.assert_array_equal(tensor_to_bgr(torch.tensor([0.5, 0.2, 0.1]).view(3, 1, 1)), [[[26, 51, 128]]])


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_downsampling_clamps_bicubic_overshoot(scale: int) -> None:
    """Verify that filtering a sharp edge keeps pixel values within [0, 1].

    Args:
        scale (int): Upscaling factor under test.
    """
    image = torch.zeros(3, 96, 96)
    image[:, :, 48:] = 1.0
    lr = bicubic_downsample(image, scale)
    assert lr.min() == 0 and lr.max() == 1


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_downsampling_preserves_linear_interiors(scale: int) -> None:
    """Check half-pixel alignment independently of the resizing implementation.

    Args:
        scale (int): Scale factor for the low-resolution ramp.
    """
    ramp = torch.linspace(0, 1, 96).view(1, 1, 96).expand(3, 96, 96)
    result = bicubic_downsample(ramp, scale)
    expected = (torch.arange(96 // scale) * scale + (scale - 1) / 2) / 95
    torch.testing.assert_close(result[0, 5, 2:-2], expected[2:-2])
