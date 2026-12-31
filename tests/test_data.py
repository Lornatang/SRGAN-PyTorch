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

from srgan.config import BenchmarkSource, Config
from srgan.data.dataset import BenchmarkDataset, TrainingDataset, build_training_data


def test_snapshot_pins_revision_and_uses_selected_split(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the requested revision, split, shard order and recorded hashes.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        monkeypatch (pytest.MonkeyPatch): Replaces the Hub download with a local snapshot.
    """
    write_shard(tmp_path, [make_image_pair("a.png")], "test-00000-of-00002.parquet")
    write_shard(tmp_path, [make_image_pair("b.png")], "test-00001-of-00002.parquet")
    write_shard(tmp_path, [make_image_pair("ignore.png")], "train-00000-of-00001.parquet")

    fetch = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("srgan.data.dataset.snapshot_download", fetch)
    data = BenchmarkDataset(BenchmarkSource("org/example", "test", "v2"), 2)
    fetch.assert_called_once_with("org/example", repo_type="dataset", revision="v2", allow_patterns=["data/test-*.parquet"])
    assert len(data) == 2 and data[1]["name"] == "b.png"
    assert data.metadata["revision"] == tmp_path.name
    assert len(data.metadata["sha256"]) == 2
    assert not list(tmp_path.rglob("*.png"))


@pytest.mark.parametrize("file", ["test-00000-of-00002.parquet", "test-00001-of-00001.parquet", "test-bad.parquet"])
def test_dataset_rejects_incomplete_or_malformed_shards(tmp_path: Path, file: str) -> None:
    """Check that missing or incorrectly numbered shards are rejected.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        file (str): Shard filename describing an invalid or incomplete split.
    """
    write_shard(tmp_path, [make_image_pair()], file)
    with pytest.raises(ValueError, match="shard"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)


@pytest.mark.parametrize("expected_count", [1, 3])
def test_benchmark_dataset_requires_expected_pair_count(tmp_path: Path, expected_count: int) -> None:
    """Reject both missing and excess pairs at the configured scale.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        expected_count (int): Number of pairs required by the recipe.
    """
    write_shard(tmp_path, [make_image_pair("a.png"), make_image_pair("b.png")])
    source = BenchmarkSource(str(tmp_path), expected_count=expected_count)
    with pytest.raises(ValueError, match=f"expected {expected_count} pairs, found 2"):
        BenchmarkDataset(source, 2)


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
def test_benchmark_dataset_rejects_invalid_pairs(tmp_path: Path, changes: dict, message: str) -> None:
    """Check that malformed benchmark pairs produce a specific diagnostic.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
        changes (dict): Fields to replace in a valid pair.
        message (str): Pattern expected in the validation error.
    """
    write_shard(tmp_path, [make_image_pair() | changes])
    with pytest.raises(ValueError, match=message):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)[0]


def test_dataset_rejects_missing_columns_and_splits(tmp_path: Path) -> None:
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


def test_benchmark_dataset_uses_recipe_constraints(tmp_path: Path) -> None:
    """Apply the configured degradation and pair count to a real-image benchmark.

    Args:
        tmp_path (Path): Temporary local snapshot parent.
    """
    root = Path(tmp_path, "Paired")
    write_shard(root, [make_image_pair() | {"degradation": "real"}])
    source = BenchmarkSource(str(root), degradation="real", expected_count=1)
    assert len(BenchmarkDataset(source, 2)) == 1


def test_benchmark_dataset_rejects_duplicate_filenames(tmp_path: Path) -> None:
    """Check that filenames differing only in case are treated as duplicates.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    write_shard(tmp_path, [make_image_pair("a.png"), make_image_pair("A.png")])
    with pytest.raises(ValueError, match="Duplicate"):
        BenchmarkDataset(BenchmarkSource(str(tmp_path)), 2)


def test_benchmark_dataset_reads_stored_pairs_at_requested_scale(tmp_path: Path) -> None:
    """Verify that the selected scale preserves the stored input and target pixels.

    Args:
        tmp_path (Path): Temporary directory for the Parquet snapshot.
    """
    write_shard(tmp_path, [make_image_pair(scale=2), make_image_pair(scale=4, value=255) | {"gt": encode_image(np.zeros((128, 160, 3), np.uint8))}])
    data = BenchmarkDataset(BenchmarkSource(str(tmp_path)), 4)
    assert len(data) == 1
    assert data[0]["lr"].min() == 1 and data[0]["gt"].max() == 0


def test_training_dataset_requires_one_global_batch(sample_config: Config) -> None:
    """Reject a training split smaller than one global batch.

    Args:
        sample_config (Config): Recipe with three training images.
    """
    with pytest.raises(ValueError, match="global batch"):
        TrainingDataset(replace(sample_config, data=replace(sample_config.data, batch_size=4)))


def test_training_data_uses_all_originals_and_stored_validation_pairs(sample_config: Config) -> None:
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


def test_validation_batches_group_by_shape_and_rank(sample_config: Config, tmp_path: Path) -> None:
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
    _, batches, metadata = build_training_data(cfg, device)
    assert sorted(len(batch["name"]) for batch in batches["B"]) == [1, 2, 2, 2]
    assert {batch["gt"].shape[-2] for batch in batches["B"]} == {64, 72}
    validation = []
    for rank in range(2):
        _, batches, info = build_training_data(cfg, device, rank=rank, world_size=2)
        assert info == metadata
        assert len(batches["A"]) == 1 - rank
        validation.extend(name for batch in batches["B"] for name in batch["name"])
    assert sorted(validation) == [row["filename"] for row in rows]


def test_training_partitions_global_batch_across_ranks(sample_config: Config) -> None:
    """Check that both ranks together consume exactly one global batch.

    Args:
        sample_config (Config): Three training originals and a global batch of two.
    """
    device = torch.device("cpu")
    full, _, _ = build_training_data(sample_config, device)
    originals = []
    for rank in range(2):
        train, _, _ = build_training_data(sample_config, device, rank=rank, world_size=2)
        assert train.batch_size == 1
        originals.extend(next(iter(train))["name"])
    assert sorted(originals) == sorted(next(iter(full))["name"])
    with pytest.raises(ValueError, match="divisible"):
        build_training_data(sample_config, device, world_size=3)


def test_training_batches_contain_uint8_crops(sample_config: Config) -> None:
    """Keep high-resolution crops in uint8 until the training device receives them.

    Args:
        sample_config (Config): Training recipe with 96-pixel crops.
    """
    train, _, _ = build_training_data(sample_config, torch.device("cpu"))
    batch = next(iter(train))
    assert batch["gt"].shape == (2, 3, 96, 96)
    assert batch["gt"].dtype == torch.uint8 and "lr" not in batch
