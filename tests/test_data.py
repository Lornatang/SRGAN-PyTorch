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
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from conftest import cell, pair, write

from srgan.config import Source
from srgan.data.dataset import PairedDataset, TrainingDataset, training_loaders
from srgan.metrics.quality import image_quality
from srgan.utils.image import crop_patch, downsample, to_bgr, to_tensor


def test_snapshot_pins_revision_and_uses_selected_split(tmp_path, monkeypatch):
    """Check the requested revision, split, shard order and recorded hashes.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        monkeypatch (pytest.MonkeyPatch): Replaces the Hub download with a local snapshot.
    """
    write(tmp_path, [pair("a.png")], "test-00000-of-00002.parquet")
    write(tmp_path, [pair("b.png")], "test-00001-of-00002.parquet")
    write(tmp_path, [pair("ignore.png")], "train.parquet")

    fetch = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("srgan.data.dataset.snapshot_download", fetch)
    data = PairedDataset(Source("org/example", "test", "v2"), 2)
    fetch.assert_called_once_with("org/example", repo_type="dataset", revision="v2", allow_patterns=["data/test-*.parquet"])
    assert len(data) == 2 and data[1]["name"] == "b.png"
    assert data.metadata["revision"] == tmp_path.name
    assert len(data.metadata["sha256"]) == 2
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("file", ["test-00000-of-00002.parquet", "test-00001-of-00001.parquet", "test-bad.parquet"])
def test_missing_shards(tmp_path, file):
    """Check that missing or incorrectly numbered shards are rejected.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        file (str): Shard filename describing an invalid or incomplete split.
    """
    write(tmp_path, [pair()], file)
    with pytest.raises(ValueError, match="shard"):
        PairedDataset(Source(str(tmp_path)), 2)


@pytest.mark.parametrize("name,count", [("Set5", 1), ("Set14", 13), ("Set5", 6)])
def test_incomplete_benchmark(tmp_path, name, count):
    """Check the exact image count required by each named benchmark.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        name (str): Benchmark directory name.
        count (int): Incorrect number of image pairs to write.
    """
    root = Path(tmp_path, name)
    write(root, [pair(f"{i}.png") for i in range(count)])
    with pytest.raises(ValueError, match="expected"):
        PairedDataset(Source(str(root)), 2)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"degradation": "unknown"}, "bicubic"),
        ({"filename": "../a.png"}, "filename"),
        ({"scale": 4}, "pairs"),
        ({"lr": b"bad"}, "embedded"),
        ({"scale": 2.1}, "integer"),
        ({"gt": {"bytes": b"bad"}}, "decode"),
        ({"lr": cell(np.zeros((11, 12, 3), np.uint8))}, "size mismatch"),
    ],
)
def test_reject_bad_pairs(tmp_path, changes, message):
    """Check that malformed benchmark pairs produce a specific diagnostic.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        changes (dict): Fields to replace in a valid pair.
        message (str): Pattern expected in the validation error.
    """
    write(tmp_path, [pair() | changes])
    with pytest.raises(ValueError, match=message):
        PairedDataset(Source(str(tmp_path)), 2)[0]


def test_reject_old_schema_and_wrong_split(tmp_path):
    """Check the errors for a missing column and an unavailable split.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    row = pair()
    del row["degradation"]
    write(tmp_path, [row])
    with pytest.raises(ValueError, match="degradation"):
        PairedDataset(Source(str(tmp_path)), 2)
    with pytest.raises(FileNotFoundError, match="train"):
        PairedDataset(Source(str(tmp_path), "train"), 2)


def test_duplicates(tmp_path):
    """Check that filenames differing only in case are treated as duplicates.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    write(tmp_path, [pair("a.png"), pair("A.png")])
    with pytest.raises(ValueError, match="Duplicate"):
        PairedDataset(Source(str(tmp_path)), 2)


def test_read_fixed_pixels_and_requested_scale(tmp_path):
    """Verify that the selected scale preserves the stored input and target pixels.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    write(tmp_path, [pair(scale=2), pair(scale=4, value=255) | {"gt": cell(np.zeros((128, 160, 3), np.uint8))}])
    data = PairedDataset(Source(str(tmp_path)), 4)
    assert len(data) == 1
    assert data[0]["lr"].min() == 1 and data[0]["gt"].max() == 0


def test_local_folder_of_images_is_not_a_dataset(tmp_path):
    """Check that a bare image directory cannot be used as a Parquet snapshot.

    Args:
        tmp_path (Path): Temporary directory containing only a PNG image.
    """
    Path(tmp_path, "example.png").write_bytes(pair()["lr"]["bytes"])
    with pytest.raises(FileNotFoundError, match="Parquet"):
        PairedDataset(Source(str(tmp_path)), 2)


def test_snapshot_layout_and_training_size(tmp_path, monkeypatch, recipe):
    """Require numbered shards under data and accept new ImageNet snapshot sizes.

    Args:
        tmp_path (Path): Temporary snapshot directory.
        monkeypatch (pytest.MonkeyPatch): Resolves the repository to the synthetic snapshot.
        recipe (Config): Training recipe reserving one validation image.
    """
    source = Source("ChangyuLiu/ImageNet", "validation")
    config = replace(recipe, data=replace(recipe.data, train=source))
    monkeypatch.setattr("srgan.data.dataset.snapshot_download", Mock(return_value=str(tmp_path)))
    rows = [{"filename": f"{i}.png", "image": pair()["gt"]} for i in range(3)]
    path = write(tmp_path, rows, "validation-00000-of-00001.parquet")
    assert len(TrainingDataset(config)) == 2
    path.rename(Path(tmp_path, path.name))
    write(tmp_path, rows, "validation.parquet")
    with pytest.raises(FileNotFoundError, match="Parquet"):
        TrainingDataset(config)


def test_training_and_validation_disjoint_and_stable(recipe):
    """Check that training crops vary while the separate holdout stays fixed.

    Args:
        recipe (Config): Training recipe with three originals and one held-out image.
    """
    train, val, metadata = training_loaders(recipe, torch.device("cpu"))
    assert len(train.dataset) == 2 and len(val) == 1
    assert set(train.dataset.indices).isdisjoint(train.dataset.holdout)
    assert metadata["holdout"] == val[0]["name"]
    assert metadata["sha256"] and metadata["training_images"] == 2
    torch.testing.assert_close(val[0]["lr"], downsample(val[0]["gt"], recipe.model.scale))
    initial = train.dataset[0]["gt"]
    torch.testing.assert_close(train.dataset[0]["gt"], initial)
    train.dataset.epoch.fill_(1)
    assert not torch.equal(train.dataset[0]["gt"], initial)
    train.dataset.epoch.zero_()
    torch.testing.assert_close(train.dataset[0]["gt"], initial)


def test_group_validation_and_partition_global_batches(recipe, tmp_path):
    """Keep same-size batches and partition each image exactly once across ranks.

    Args:
        recipe (Config): Small recipe with a global training batch of two.
        tmp_path (Path): Directory for originals with two distinct crop sizes.
    """
    rows = [{"filename": f"{i}.png", "image": cell(np.zeros((80 + i % 2 * 8, 96, 3), np.uint8))} for i in range(9)]
    write(tmp_path, rows)
    data = replace(recipe.data, train=Source(str(tmp_path)), holdout=7, validation_batch_size=2)
    cfg = replace(recipe, data=data)
    device = torch.device("cpu")
    full, batches, metadata = training_loaders(cfg, device)
    assert sorted(len(batch["name"]) for batch in batches) == [1, 2, 2, 2]
    assert {batch["gt"].shape[-1] for batch in batches} == {80, 88}
    originals = []
    validation = []
    for rank in range(2):
        train, val, info = training_loaders(cfg, device, rank=rank, world_size=2)
        assert info == metadata and train.batch_size == 1
        originals.extend(next(iter(train))["name"])
        validation.extend(name for batch in val for name in batch["name"])
    assert sorted(originals) == sorted(next(iter(full))["name"])
    assert sorted(validation) == sorted(metadata["holdout"])
    with pytest.raises(ValueError, match="divisible"):
        training_loaders(cfg, device, world_size=3)


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_training_crops_before_downsampling_and_batching(recipe, scale):
    """Verify that each low-resolution input comes from its corresponding target crop.

    Args:
        recipe (Config): Training recipe with three originals and one held-out image.
        scale (int): Upscaling factor under test.
    """
    cfg = replace(recipe, model=replace(recipe.model, scale=scale))
    train, _, _ = training_loaders(cfg, torch.device("cpu"))
    batch = next(iter(train))
    assert batch["gt"].shape == (2, 3, 96, 96)
    assert batch["gt"].dtype == torch.uint8 and "lr" not in batch
    gt = batch["gt"].float().div_(255)
    lr = downsample(gt, scale)
    assert lr.shape == (2, 3, 96 // scale, 96 // scale)
    torch.testing.assert_close(lr, torch.stack([downsample(image, scale) for image in gt]))


def test_undersized_patch_and_rgb_rounding():
    """Check edge padding, channel order and rounding to 8-bit pixels."""
    patch = crop_patch(np.full((1, 19, 3), [0, 127, 255], np.uint8), 64)
    assert patch.dtype == np.uint8
    rgb = torch.tensor([1.0, 127 / 255, 0.0]).view(3, 1, 1)
    torch.testing.assert_close(to_tensor(patch), rgb.expand(3, 64, 64))
    np.testing.assert_array_equal(to_bgr(torch.tensor([0.5, 0.2, 0.1]).view(3, 1, 1)), [[[26, 51, 128]]])


def test_image_quality_is_per_image_and_keeps_negative_correlation():
    """Distinguish identical and inverted checkerboards in one batch."""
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
def test_training_limits_bicubic_overshoot(scale):
    """Verify that filtering a sharp edge keeps pixel values within [0, 1].

    Args:
        scale (int): Upscaling factor under test.
    """
    image = torch.zeros(3, 96, 96)
    image[:, :, 48:] = 1.0
    lr = downsample(image, scale)
    assert lr.min() == 0 and lr.max() == 1


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_bicubic_preserves_linear_interiors(scale):
    """Check half-pixel alignment independently of the resizing implementation.

    Args:
        scale (int): Scale factor for the low-resolution ramp.
    """
    ramp = torch.linspace(0, 1, 96).view(1, 1, 96).expand(3, 96, 96)
    result = downsample(ramp, scale)
    expected = (torch.arange(96 // scale) * scale + (scale - 1) / 2) / 95
    torch.testing.assert_close(result[0, 5, 2:-2], expected[2:-2])


def test_psnr_crops_before_luminance_conversion():
    """Check BT.601 red-channel contribution and border exclusion."""
    gt = torch.zeros(1, 3, 32, 32)
    sr = gt.clone()
    sr[:, 0] = 1
    sr[:, :, :4] = 1
    psnr, _ = image_quality(sr, gt, border=4, y_only=True)
    assert psnr.item() == pytest.approx(-20 * np.log10(65.481 / 255), abs=1e-5)
