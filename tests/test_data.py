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
"""Exercise paired images, degradation and image quality measurements."""

import cv2
import numpy as np
import pytest
import torch


def test_empty_and_unpaired_images_fail_early(tmp_path):
    """Report an empty folder or a missing target before iteration.

    Args:
        tmp_path: Isolated image directories.
    """
    from srgan.data import ImageDataset

    lr, gt = tmp_path / "lr", tmp_path / "gt"
    lr.mkdir()
    gt.mkdir()
    with pytest.raises(ValueError, match="empty"):
        ImageDataset(gt, 2)
    cv2.imwrite(str(lr / "test.png"), np.zeros((16, 16, 3), np.uint8))
    with pytest.raises(FileNotFoundError, match="test.png"):
        ImageDataset(gt, 2, lr)


def test_dataset_rgb_and_degradation(tmp_path):
    """Read normalized RGB and ignore non-image files.

    Args:
        tmp_path: Temporary training directory.
    """
    from srgan.data import ImageDataset

    image = np.full((64, 64, 3), [0, 127, 255], dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "a.png"), image)
    (tmp_path / "README.txt").write_text("ignored")
    data = ImageDataset(tmp_path, 4)
    assert len(data) == 1
    sample = data[0]
    assert sample["lr"].shape == (3, 16, 16)
    torch.testing.assert_close(sample["gt"][:, 0, 0], torch.tensor([1.0, 127 / 255, 0.0]))
    torch.testing.assert_close(sample["lr"][:, 0, 0], torch.tensor([1.0, 127 / 255, 0.0]))


def test_augmentation_stays_aligned():
    """Keep the same scene in both crops after rotation and flipping."""
    from srgan.data import augment

    lr = torch.arange(144).reshape(1, 1, 12, 12)
    gt = lr.repeat_interleave(4, -2).repeat_interleave(4, -1)
    source, target = augment(lr, gt, 32, 4)
    torch.testing.assert_close(target[:, :, ::4, ::4], source)
    assert target.shape[-2:] == (32, 32)


def test_image_quality_is_per_image_and_keeps_negative_correlation():
    """Distinguish identical and inverted checkerboards in one batch."""
    from srgan.metrics import image_quality

    tiles = torch.arange(64) // 4
    gt = ((tiles[:, None] + tiles) % 2).float().expand(2, 3, 64, 64).contiguous()
    sr = gt.clone()
    sr[0] = 1 - gt[0]
    psnr, ssim = image_quality(sr, gt, border=4, y_only=False)
    assert psnr.tolist() == pytest.approx([0.0, 80.0], abs=1e-4)
    assert ssim[0] < -0.9 and ssim[1] > 0.99


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_bicubic_preserves_linear_interiors(scale):
    """Check half-pixel alignment independently of the resizing implementation.

    Args:
        scale: Scale factor for the low-resolution ramp.
    """
    from srgan.data.degradation import downsample

    ramp = torch.arange(96, dtype=torch.float32).view(1, 1, 96).expand(3, 96, 96)
    result = downsample(ramp, scale)
    expected = torch.arange(96 // scale) * scale + (scale - 1) / 2
    torch.testing.assert_close(result[0, 5, 2:-2], expected[2:-2])


def test_psnr_crops_before_luminance_conversion():
    """Check BT.601 red-channel contribution and border exclusion."""
    from srgan.metrics import image_quality

    gt = torch.zeros(1, 3, 32, 32)
    sr = gt.clone()
    sr[:, 0] = 1
    sr[:, :, :4] = 1
    psnr, _ = image_quality(sr, gt, border=4, y_only=True)
    assert psnr.item() == pytest.approx(-20 * np.log10(65.481 / 255), abs=1e-5)
