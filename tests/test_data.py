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
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch


def test_empty_training_directory(tmp_path):
    """Report an empty image folder before starting the first epoch.

    Args:
        tmp_path (Path): Empty training directory.
    """
    from srgan import Config
    from srgan.engine.trainer import training_loader

    with pytest.raises(ValueError, match="empty"):
        training_loader(Config(train_dir=str(tmp_path)), torch.device("cpu"))


@pytest.mark.parametrize("missing", ["gt", "lr"])
def test_unpaired_validation_images(tmp_path, missing):
    """Reject unmatched names on either side instead of scoring a subset.

    Args:
        tmp_path (Path): Validation directory.
        missing (str): Side of the pair missing one file.
    """
    from srgan import Config
    from srgan.engine.evaluator import validation_loaders

    for folder, side in [("gt", 64), ("lr", 16)]:
        path = Path(tmp_path, "Set5", "x4", folder)
        path.mkdir(parents=True)
        image = np.zeros((side, side, 3), np.uint8)
        assert cv2.imwrite(str(Path(path, "paired.png")), image)
        if folder != missing:
            assert cv2.imwrite(str(Path(path, "single.png")), image)
    with pytest.raises(FileNotFoundError, match="single.png"):
        validation_loaders(Config(validation_dirs=(str(Path(tmp_path, "Set5")),)))


def test_validation_preserves_fixed_images_and_checks_dimensions(tmp_path):
    """Use the supplied LR pixels and reject an incorrectly sized pair.

    Args:
        tmp_path (Path): Root of a synthetic x4 evaluation dataset.
    """
    from srgan import Config
    from srgan.engine.evaluator import validation_loaders

    root = Path(tmp_path, "Set5", "x4")
    for folder, shape, value in [("gt", (64, 80), 0), ("lr", (16, 20), 255)]:
        Path(root, folder).mkdir(parents=True)
        assert cv2.imwrite(str(Path(root, folder, "scene.png")), np.full((*shape, 3), value, np.uint8))
    loader = validation_loaders(Config(validation_dirs=(str(root.parent),)))["Set5"]
    sample = next(iter(loader))
    assert sample["gt"].shape == (1, 3, 64, 80)
    assert sample["gt"].count_nonzero() == 0
    assert sample["lr"].min() == 1
    assert cv2.imwrite(str(Path(root, "lr", "scene.png")), np.zeros((17, 20, 3), np.uint8))
    with pytest.raises(ValueError, match="scene.png"):
        next(iter(loader))


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_training_crops_before_downsampling_and_batching(tmp_path, scale):
    """Batch arbitrary originals, including a tiny image, as aligned RGB patches.

    Args:
        tmp_path (Path): Directory of high-resolution originals.
        scale (int): Magnification for this training run.
    """
    from srgan import Config
    from srgan.data.degradation import downsample
    from srgan.engine.trainer import training_loader

    image = np.random.default_rng(4).integers(0, 256, (75, 103, 3), dtype=np.uint8)
    small = np.full((1, 19, 3), [0, 127, 255], np.uint8)
    assert cv2.imwrite(str(Path(tmp_path, "photo.png")), image)
    assert cv2.imwrite(str(Path(tmp_path, "tiny.png")), small)
    Path(tmp_path, "README.txt").write_text("ignored")
    config = Config(train_dir=str(tmp_path), patch_size=64, scale=scale, workers=0, batch_size=2)
    loader = training_loader(config, torch.device("cpu"))
    batch = next(iter(loader))
    assert sorted(batch["name"]) == ["photo.png", "tiny.png"]
    assert batch["gt"].shape == (2, 3, 64, 64)
    assert batch["lr"].shape == (2, 3, 64 // scale, 64 // scale)
    for gt, lr in zip(batch["gt"], batch["lr"], strict=True):
        torch.testing.assert_close(lr, downsample(gt, scale))
    rgb = torch.tensor([1.0, 127 / 255, 0.0]).view(3, 1, 1)
    torch.testing.assert_close(batch["gt"][batch["name"].index("tiny.png")], rgb.expand(3, 64, 64))


def test_training_samples_fresh_crops(tmp_path):
    """Sample different source pixels on repeated reads of the same image.

    Args:
        tmp_path (Path): Directory with an image encoding pixel coordinates.
    """
    import random

    from srgan import Config
    from srgan.engine.trainer import training_loader

    ramp = np.arange(200, dtype=np.uint8)[None, :].repeat(96, axis=0)
    assert cv2.imwrite(str(Path(tmp_path, "ramp.png")), ramp)
    config = Config(train_dir=str(tmp_path), workers=0, batch_size=1)
    loader = training_loader(config, torch.device("cpu"))
    state = random.getstate()
    try:
        random.seed(7)
        offsets = {batch["gt"].min().item() for _ in range(4) for batch in loader}
    finally:
        random.setstate(state)
    assert len(offsets) > 1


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


@pytest.mark.parametrize("y_only", [True, False])
def test_ssim_of_constant_images_matches_luminance_term(y_only):
    """Check the analytic SSIM of two uniform images across the full intensity range.

    Args:
        y_only (bool): Whether to quantize BT.601 luminance or the original channels.
    """
    from srgan.metrics import image_quality

    levels = torch.arange(1, 256, dtype=torch.float32).view(-1, 1, 1, 1)
    sr = levels.expand(-1, 3, 16, 16)
    _, ssim = image_quality(sr / 255, (sr - 1) / 255, border=0, y_only=y_only)
    x = levels.flatten().double()
    y = x - 1
    if y_only:
        x, y = (torch.round(16 + v * 219 / 255) for v in (x, y))
    c1 = (0.01 * 255) ** 2
    expected = (2 * x * y + c1) / (x.square() + y.square() + c1)
    torch.testing.assert_close(ssim.double(), expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_training_limits_bicubic_overshoot(tmp_path, scale):
    """Keep the training input normalized across a black-to-white step.

    Args:
        tmp_path (Path): Training image directory.
        scale (int): Downsampling factor.
    """
    from srgan.data import TrainingDataset

    image = np.zeros((96, 96, 3), np.uint8)
    image[:, 48:] = 255
    assert cv2.imwrite(str(Path(tmp_path, "edge.png")), image)
    lr = TrainingDataset(tmp_path, scale, 96)[0]["lr"]
    assert lr.min() == 0 and lr.max() == 1


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_bicubic_preserves_linear_interiors(scale):
    """Check half-pixel alignment independently of the resizing implementation.

    Args:
        scale (int): Scale factor for the low-resolution ramp.
    """
    from srgan.data.degradation import downsample

    ramp = torch.linspace(0, 1, 96).view(1, 1, 96).expand(3, 96, 96)
    result = downsample(ramp, scale)
    expected = (torch.arange(96 // scale) * scale + (scale - 1) / 2) / 95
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
