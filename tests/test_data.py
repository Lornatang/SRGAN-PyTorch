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
from conftest import encode_image, make_image_pair, write_shard

from srgan.config import BenchmarkSource, DatasetSource, load_config
from srgan.data.dataset import BenchmarkDataset, TrainingDataset, build_training_data
from srgan.metrics.quality import compute_psnr_ssim
from srgan.utils.image import bgr_to_tensor, crop_patch, downsample_image, tensor_to_bgr


def test_snapshot_pins_revision_and_uses_selected_split(tmp_path, monkeypatch):
    """Check the requested revision, split, shard order and recorded hashes.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        monkeypatch (pytest.MonkeyPatch): Replaces the Hub download with a local snapshot.
    """
    write_shard(tmp_path, [make_image_pair("a.png")], "test-00000-of-00002.parquet")
    write_shard(tmp_path, [make_image_pair("b.png")], "test-00001-of-00002.parquet")
    write_shard(tmp_path, [make_image_pair("ignore.png")], "train.parquet")

    fetch = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("srgan.data.dataset.snapshot_download", fetch)
    data = BenchmarkDataset(BenchmarkSource("org/example", "test", "v2"), 2)
    fetch.assert_called_once_with("org/example", repo_type="dataset", revision="v2", allow_patterns=["data/test-*.parquet"])
    assert len(data) == 2 and data[1]["name"] == "b.png"
    assert data.metadata["revision"] == tmp_path.name
    assert len(data.metadata["sha256"]) == 2
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("file", ["test-00000-of-00002.parquet", "test-00001-of-00001.parquet", "test-bad.parquet"])
def test_dataset_rejects_incomplete_or_malformed_shards(tmp_path, file):
    """Check that missing or incorrectly numbered shards are rejected.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        file (str): Shard filename describing an invalid or incomplete split.
    """
    write_shard(tmp_path, [make_image_pair()], file)
    with pytest.raises(ValueError, match="shard"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)


@pytest.mark.parametrize("name,count", [("Set5", 1), ("Set14", 13), ("Set5", 6), ("BSD100", 99)])
def test_benchmark_dataset_requires_expected_pair_count(tmp_path, name, count):
    """Check the exact image count required by each named benchmark.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        name (str): Benchmark directory name.
        count (int): Incorrect number of image pairs to write.
    """
    root = Path(tmp_path, name)
    write_shard(root, [make_image_pair(f"{i}.png") for i in range(count)])
    with pytest.raises(ValueError, match="expected"):
        source = next(src for src in load_config("srgan-x2").evaluation.benchmarks if src.name == name)
        BenchmarkDataset(replace(source, dataset=str(root), revision=None), 2)


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"degradation": "unknown"}, "bicubic"),
        ({"filename": "../a.png"}, "filename"),
        ({"scale": 4}, "pairs"),
        ({"lr": b"bad"}, "embedded"),
        ({"scale": 2.1}, "integer"),
        ({"gt": {"bytes": b"bad"}}, "decode"),
        ({"lr": encode_image(np.zeros((11, 12, 3), np.uint8))}, "size mismatch"),
    ],
)
def test_benchmark_dataset_rejects_invalid_pairs(tmp_path, changes, message):
    """Check that malformed benchmark pairs produce a specific diagnostic.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        changes (dict): Fields to replace in a valid pair.
        message (str): Pattern expected in the validation error.
    """
    write_shard(tmp_path, [make_image_pair() | changes])
    with pytest.raises(ValueError, match=message):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)[0]


def test_dataset_rejects_missing_columns_and_splits(tmp_path):
    """Check the errors for a missing column and an unavailable split.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    row = make_image_pair()
    del row["degradation"]
    write_shard(tmp_path, [row])
    with pytest.raises(ValueError, match="degradation"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)
    with pytest.raises(FileNotFoundError, match="train"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path), "train"), 2)


def test_benchmark_dataset_uses_recipe_constraints(tmp_path):
    """Read real pairs and ignore any size suggested by the directory name.

    Args:
        tmp_path: Temporary local snapshot parent.
    """
    root = Path(tmp_path, "Set5")
    write_shard(root, [make_image_pair() | {"degradation": "real"}])
    source = BenchmarkSource(str(root), degradation="real", expected_count=1)
    assert len(BenchmarkDataset(source, 2)) == 1


def test_benchmark_dataset_rejects_duplicate_filenames(tmp_path):
    """Check that filenames differing only in case are treated as duplicates.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    write_shard(tmp_path, [make_image_pair("a.png"), make_image_pair("A.png")])
    with pytest.raises(ValueError, match="Duplicate"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)


def test_benchmark_dataset_reads_stored_pairs_at_requested_scale(tmp_path):
    """Verify that the selected scale preserves the stored input and target pixels.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    write_shard(tmp_path, [make_image_pair(scale=2), make_image_pair(scale=4, value=255) | {"gt": encode_image(np.zeros((128, 160, 3), np.uint8))}])
    data = BenchmarkDataset(BenchmarkSource(str(tmp_path)), 4)
    assert len(data) == 1
    assert data[0]["lr"].min() == 1 and data[0]["gt"].max() == 0


def test_dataset_rejects_image_directories(tmp_path):
    """Check that a bare image directory cannot be used as a Parquet snapshot.

    Args:
        tmp_path (Path): Temporary directory containing only a PNG image.
    """
    Path(tmp_path, "example.png").write_bytes(make_image_pair()["lr"]["bytes"])
    with pytest.raises(FileNotFoundError, match="Parquet"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)


def test_training_dataset_requires_numbered_shards_and_accepts_new_sizes(tmp_path, monkeypatch, sample_config):
    """Require numbered shards under data and accept new ImageNet snapshot sizes.

    Args:
        tmp_path (Path): Temporary snapshot directory.
        monkeypatch (pytest.MonkeyPatch): Resolves the repository to the synthetic snapshot.
        sample_config (Config): Training recipe with a global batch of two.
    """
    source = DatasetSource("ChangyuLiu/ImageNet", "validation")
    config = replace(sample_config, data=replace(sample_config.data, train=source))
    monkeypatch.setattr("srgan.data.dataset.snapshot_download", Mock(return_value=str(tmp_path)))
    rows = [{"filename": f"{i}.png", "image": make_image_pair()["gt"]} for i in range(3)]
    path = write_shard(tmp_path, rows, "validation-00000-of-00001.parquet")
    assert len(TrainingDataset(config)) == len(rows)
    with pytest.raises(ValueError, match="global batch"):
        TrainingDataset(replace(config, data=replace(config.data, batch_size=4)))
    path.rename(Path(tmp_path, path.name))
    write_shard(tmp_path, rows, "validation.parquet")
    with pytest.raises(FileNotFoundError, match="Parquet"):
        TrainingDataset(config)


def test_training_data_uses_all_originals_and_stored_validation_pairs(sample_config):
    """Keep every original for repeatable crops and use the stored benchmark inputs.

    Args:
        sample_config (Config): Training recipe with three originals and two benchmarks.
    """
    pair = make_image_pair(value=0) | {"lr": make_image_pair(value=255)["lr"]}
    write_shard(Path(sample_config.evaluation.benchmarks[0].dataset), [pair])
    train, val, metadata = build_training_data(sample_config, torch.device("cpu"))
    assert len(train.dataset) == metadata["train"]["rows"] == 3
    assert {sample["name"] for sample in train.dataset} == {"0.png", "1.png", "2.png"}
    assert metadata["train"]["sha256"] and metadata["benchmarks"]["A"]["sha256"]
    assert {name: info["num_images"] for name, info in metadata["benchmarks"].items()} == {"A": 1, "B": 2}
    assert val["A"][0]["lr"].eq(1).all() and val["A"][0]["gt"].eq(0).all()
    assert val["B"][0]["gt"].shape == (2, 3, 64, 80)
    initial = train.dataset[0]["gt"]
    torch.testing.assert_close(train.dataset[0]["gt"], initial)
    train.dataset.epoch.fill_(1)
    assert not torch.equal(train.dataset[0]["gt"], initial)
    train.dataset.epoch.zero_()
    torch.testing.assert_close(train.dataset[0]["gt"], initial)


def test_training_data_groups_benchmarks_and_partitions_global_batches(sample_config, tmp_path):
    """Group pairs by both dimensions and partition them without padding across ranks.

    Args:
        sample_config (Config): Small recipe with a global training batch of two.
        tmp_path (Path): Directory for benchmark images with equal widths and different heights.
    """
    rows = [make_image_pair(f"{i}.png") for i in range(7)]
    for pair in rows[::2]:
        pair["lr"] = encode_image(np.zeros((36, 40, 3), np.uint8))
        pair["gt"] = encode_image(np.zeros((72, 80, 3), np.uint8))
    write_shard(Path(tmp_path, "B"), rows)
    cfg = replace(sample_config, data=replace(sample_config.data, validation_batch_size=2))
    device = torch.device("cpu")
    full, batches, metadata = build_training_data(cfg, device)
    assert sorted(len(batch["name"]) for batch in batches["B"]) == [1, 2, 2, 2]
    assert {batch["gt"].shape[-2] for batch in batches["B"]} == {64, 72}
    originals = []
    validation = []
    for rank in range(2):
        train, val, info = build_training_data(cfg, device, rank=rank, world_size=2)
        assert info == metadata and train.batch_size == 1
        originals.extend(next(iter(train))["name"])
        assert len(val["A"]) == 1 - rank
        validation.extend(name for batch in val["B"] for name in batch["name"])
    assert sorted(originals) == sorted(next(iter(full))["name"])
    assert sorted(validation) == [row["filename"] for row in rows]
    with pytest.raises(ValueError, match="divisible"):
        build_training_data(cfg, device, world_size=3)


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_training_data_batches_uint8_crops_before_downsampling(sample_config, scale):
    """Verify that each low-resolution input comes from its corresponding target crop.

    Args:
        sample_config (Config): Training recipe with three originals and two benchmarks.
        scale (int): Upscaling factor under test.
    """
    cfg = replace(sample_config, model=replace(sample_config.model, scale=scale))
    train, _, _ = build_training_data(cfg, torch.device("cpu"))
    batch = next(iter(train))
    assert batch["gt"].shape == (2, 3, 96, 96)
    assert batch["gt"].dtype == torch.uint8 and "lr" not in batch
    gt = batch["gt"].float().div_(255)
    lr = downsample_image(gt, scale)
    assert lr.shape == (2, 3, 96 // scale, 96 // scale)
    torch.testing.assert_close(lr, torch.stack([downsample_image(image, scale) for image in gt]))


def test_training_crop_preserves_original_orientation():
    """Use a full-size asymmetric crop to detect an unrequested flip or turn."""
    image = np.arange(96 * 96 * 3, dtype=np.uint8).reshape(96, 96, 3)
    np.testing.assert_array_equal(crop_patch(image, 96), image)


def test_image_conversion_preserves_padded_pixels_and_rounds_rgb():
    """Check edge padding, channel order and rounding to 8-bit pixels."""
    patch = crop_patch(np.full((1, 19, 3), [0, 127, 255], np.uint8), 64)
    assert patch.dtype == np.uint8
    rgb = torch.tensor([1.0, 127 / 255, 0.0]).view(3, 1, 1)
    torch.testing.assert_close(bgr_to_tensor(patch), rgb.expand(3, 64, 64))
    np.testing.assert_array_equal(tensor_to_bgr(torch.tensor([0.5, 0.2, 0.1]).view(3, 1, 1)), [[[26, 51, 128]]])


def test_image_metrics_preserve_per_image_scores_and_negative_ssim():
    """Distinguish identical and inverted checkerboards in one batch."""
    tiles = torch.arange(64) // 4
    gt = ((tiles[:, None] + tiles) % 2).float().expand(2, 3, 64, 64).contiguous()
    sr = gt.clone()
    sr[0] = 1 - gt[0]
    psnr, ssim = compute_psnr_ssim(sr, gt, border=4, y_only=False)
    assert psnr.tolist() == pytest.approx([0.0, 80.0], abs=1e-4)
    assert ssim[0] < -0.9 and ssim[1] > 0.99


@pytest.mark.parametrize("y_only", [True, False])
def test_ssim_matches_luminance_term_on_constant_images(y_only):
    """Check the analytic SSIM of two uniform images across the full intensity range.

    Args:
        y_only (bool): Whether to quantize BT.601 luminance or the original channels.
    """
    levels = torch.arange(1, 256, dtype=torch.float32).view(-1, 1, 1, 1)
    sr = levels.expand(-1, 3, 16, 16)
    _, ssim = compute_psnr_ssim(sr / 255, (sr - 1) / 255, border=0, y_only=y_only)
    x = levels.flatten().double()
    y = x - 1
    if y_only:
        x, y = (torch.round(16 + v * 219 / 255) for v in (x, y))
    c1 = (0.01 * 255) ** 2
    expected = (2 * x * y + c1) / (x.square() + y.square() + c1)
    torch.testing.assert_close(ssim.double(), expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_downsampling_clamps_bicubic_overshoot(scale):
    """Verify that filtering a sharp edge keeps pixel values within [0, 1].

    Args:
        scale (int): Upscaling factor under test.
    """
    image = torch.zeros(3, 96, 96)
    image[:, :, 48:] = 1.0
    lr = downsample_image(image, scale)
    assert lr.min() == 0 and lr.max() == 1


@pytest.mark.parametrize("scale", [2, 4, 8])
def test_downsampling_preserves_linear_interiors(scale):
    """Check half-pixel alignment independently of the resizing implementation.

    Args:
        scale (int): Scale factor for the low-resolution ramp.
    """
    ramp = torch.linspace(0, 1, 96).view(1, 1, 96).expand(3, 96, 96)
    result = downsample_image(ramp, scale)
    expected = (torch.arange(96 // scale) * scale + (scale - 1) / 2) / 95
    torch.testing.assert_close(result[0, 5, 2:-2], expected[2:-2])


def test_psnr_crops_before_luminance_conversion():
    """Check BT.601 red-channel contribution and border exclusion."""
    gt = torch.zeros(1, 3, 32, 32)
    sr = gt.clone()
    sr[:, 0] = 1
    sr[:, :, :4] = 1
    psnr, _ = compute_psnr_ssim(sr, gt, border=4, y_only=True)
    assert psnr.item() == pytest.approx(-20 * np.log10(65.481 / 255), abs=1e-5)
