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
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from srgan.config import BenchmarkSource, Config, DataConfig, DatasetSource, EvaluationConfig, ModelConfig, OptimizerConfig, TrainingConfig


def encode_image(image: np.ndarray) -> dict:
    """Encode an image as a Hugging Face image cell.

    Args:
        image (np.ndarray): OpenCV image to encode as PNG.

    Returns:
        dict: Embedded PNG bytes and a null path.
    """
    return {"bytes": cv2.imencode(".png", image)[1].tobytes(), "path": None}


def write_shard(root: Path, rows: list[dict], file: str = "test-00000-of-00001.parquet") -> Path:
    """Write one Parquet shard under the snapshot's data directory.

    Args:
        root (Path): Snapshot root directory.
        rows (list[dict]): Records to serialize in order.
        file (str): Shard filename. Defaults to a single test shard.

    Returns:
        Path: Path to the written shard.
    """
    path = Path(root, "data", file)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def make_image_pair(name: str = "a.png", scale: int = 2, value: int = 127) -> dict:
    """Build a constant-color benchmark pair at the requested scale.

    Args:
        name (str): Filename stored with the pair. Defaults to a.png.
        scale (int): Ratio of target to input dimensions. Defaults to 2.
        value (int): Intensity shared by all channels. Defaults to 127.

    Returns:
        dict: Benchmark row with embedded low-resolution and ground truth images.
    """
    return {
        "filename": name,
        "scale": scale,
        "degradation": "bicubic",
        "lr": encode_image(np.full((32, 40, 3), value, np.uint8)),
        "gt": encode_image(np.full((32 * scale, 40 * scale, 3), value, np.uint8)),
    }


@pytest.fixture
def sample_config(tmp_path: Path) -> Config:
    """Create a small training recipe with two synthetic benchmarks.

    Args:
        tmp_path (Path): Temporary directory for the three local snapshots.

    Returns:
        Config: One-epoch recipe with three originals and two benchmarks of unequal size.
    """
    rng = np.random.default_rng(7)
    rows = [{"filename": f"{i}.png", "image": encode_image(rng.integers(0, 256, (105, 129, 3), dtype=np.uint8))} for i in range(3)]
    originals = Path(tmp_path, "originals")
    benchmark_a = Path(tmp_path, "A")
    benchmark_b = Path(tmp_path, "B")
    write_shard(originals, rows, "train-00000-of-00001.parquet")
    write_shard(benchmark_a, [make_image_pair(scale=scale, value=0) for scale in (2, 4, 8)])
    write_shard(benchmark_b, [make_image_pair(name, scale, value) for scale in (2, 4, 8) for name, value in (("a.png", 127), ("b.png", 230))])
    return Config(
        model=ModelConfig(scale=2, channels=8, blocks=1),
        data=DataConfig(train=DatasetSource(str(originals), "train"), workers=0, batch_size=2),
        train=TrainingConfig(epochs=1),
        optimizer=OptimizerConfig(milestones=(1,)),
        evaluation=EvaluationConfig(benchmarks=(BenchmarkSource(str(benchmark_a)), BenchmarkSource(str(benchmark_b)))),
    )
