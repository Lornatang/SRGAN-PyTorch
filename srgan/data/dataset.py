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
import hashlib
import random
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.arrow_dataset import Dataset as ArrowDataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset, DistributedSampler, default_collate

from srgan.config import Config, DatasetSource
from srgan.utils.image import bgr_to_tensor, crop_patch

BENCHMARK_SIZES = {"set5": 5, "set14": 14, "bsd100": 100}


class _ParquetDataset(Dataset):
    """Read a complete split of numbered Parquet shards into memory-mapped Arrow tables."""

    columns: tuple[str, ...]
    indices: range | list[int]

    def __init__(self, source: DatasetSource):
        """Validate the split and select the columns required by its dataset.

        Args:
            source (DatasetSource): Hub repository or local snapshot and split.

        Raises:
            FileNotFoundError: If the snapshot or the requested split is missing.
            ValueError: If the shard sequence, schema or filenames are invalid.
        """
        root = Path(source.dataset)
        revision = None
        if not root.is_dir():
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", source.dataset):
                raise FileNotFoundError(f"Snapshot directory not found: {root}")
            root = Path(
                snapshot_download(
                    source.dataset,
                    repo_type="dataset",
                    revision=source.revision,
                    allow_patterns=[f"data/{source.split}-*.parquet"],
                )
            )
            revision = root.name
        elif source.revision is not None:
            raise ValueError("Omit revision for local snapshots")
        folder = Path(root, "data")
        paths = sorted(folder.glob(f"{source.split}-*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No numbered Parquet shards for split {source.split!r} in {folder}")
        required = set(self.columns)
        images = required.intersection({"image", "lr", "gt"})
        digests = {}
        for index, path in enumerate(paths):
            if path.name != f"{source.split}-{index:05d}-of-{len(paths):05d}.parquet":
                raise ValueError(f"Incomplete or inconsistent shard set for {source.split} at {path}")
            schema = pq.read_schema(path)
            if missing := required.difference(schema.names):
                raise ValueError(f"{path} missing columns: {sorted(missing)}")
            for name in images:
                image = schema.field(name).type
                if not pa.types.is_struct(image) or image.get_field_index("bytes") < 0:
                    raise ValueError(f"Expected embedded {name}.bytes in {path}")
            if "scale" in required and not pa.types.is_integer(schema.field("scale").type):
                raise ValueError(f"Expected integer scale in {path}")
            with path.open("rb") as handle:
                digests[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        self.rows = ArrowDataset.from_parquet([str(p) for p in paths], split=source.split, columns=list(self.columns))
        self.names = self.rows.data.column("filename").to_pylist()
        if not self.names or any(not isinstance(n, str) or Path(n).name != n or n in ("", "..") or "\\" in n for n in self.names):
            raise ValueError(f"Invalid or empty filename list in {root}")
        self.metadata = {"dataset": source.dataset, "revision": revision, "split": source.split, "sha256": digests, "rows": len(self.names)}

    def __len__(self) -> int:
        """Count the selected rows.

        Returns:
            int: Number of samples in this partition.
        """
        return len(self.indices)

    def decode_image(self, column: str, index: int) -> np.ndarray:
        """Decode one embedded image without extracting a file.

        Args:
            column (str): Image column to read, such as ``image``, ``lr`` or ``gt``.
            index (int): Row index within the selected split.

        Returns:
            np.ndarray: Unsigned 8-bit image in HWC layout and BGR channel order.

        Raises:
            ValueError: If the image bytes are missing or OpenCV cannot decode them.
        """
        data = self.rows.data.column(column)[index].as_py()
        name = self.names[index]
        if not data or not data["bytes"]:
            raise ValueError(f"Missing {column} bytes for {name}")
        image = cv2.imdecode(np.frombuffer(data["bytes"], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {column} for {name}")
        return image


class TrainingDataset(_ParquetDataset):
    """Sample repeatable training patches from the entire source split."""

    columns = ("filename", "image")

    def __init__(self, config: Config):
        """Load every original and initialize deterministic crop sampling.

        Args:
            config (Config): Training source, batch size, patch size and crop seed.

        Raises:
            ValueError: If filenames repeat or the split cannot fill one global batch.
        """
        data = config.data
        super().__init__(data.train)
        if len(set(map(str.casefold, self.names))) != len(self.names):
            raise ValueError("Duplicate training image name")
        if len(self.names) < data.batch_size:
            raise ValueError("Training images must fill at least one global batch")
        self.indices = range(len(self.names))
        self.patch_size = data.patch_size
        self.seed = config.train.seed
        self.epoch = torch.zeros((), dtype=torch.long)
        if data.workers:
            self.epoch.share_memory_()

    def __getitem__(self, index: int) -> dict:
        """Crop a target independently of worker scheduling and rank assignment.

        Args:
            index (int): Position within the training split.

        Returns:
            dict: RGB uint8 target and filename for batched downsampling.
        """
        row = self.indices[index]
        name = self.names[row]
        rng = random.Random(f"{self.seed}:{int(self.epoch)}:{name}")
        patch = crop_patch(self.decode_image("image", row), self.patch_size, rng=rng)
        return {"gt": bgr_to_tensor(patch, normalize=False), "name": name}


class BenchmarkDataset(_ParquetDataset):
    """Read stored bicubic benchmark pairs at one scale without resampling."""

    columns = ("filename", "lr", "gt", "scale", "degradation")

    def __init__(self, source: DatasetSource, scale: int):
        """Select and validate the benchmark rows for one scale.

        Args:
            source (DatasetSource): Hub or local snapshot containing the benchmark split.
            scale (int): Upscaling factor to select from the stored pairs.

        Raises:
            ValueError: If the selection is empty, a named benchmark has the wrong count,
                a filename repeats or the degradation differs from bicubic.
        """
        super().__init__(source)
        self.scale = scale
        rows = self.rows.data
        factors = rows.column("scale").to_pylist()
        methods = rows.column("degradation").to_pylist()
        self.indices = [i for i, factor in enumerate(factors) if factor == scale]
        expected = BENCHMARK_SIZES.get(source.name.casefold())
        if not self.indices or (expected and len(self.indices) != expected):
            raise ValueError(f"{source.name} x{scale} expected {expected or 'at least one'} pairs, found {len(self.indices)}")
        if any(methods[i] != "bicubic" for i in self.indices):
            raise ValueError(f"{source.name} x{scale} requires bicubic degradation")
        if len({self.names[i].casefold() for i in self.indices}) != len(self.indices):
            raise ValueError(f"Duplicate filename in {source.name} x{scale}")

    def __getitem__(self, index: int) -> dict:
        """Decode a stored pair and check its spatial dimensions.

        Args:
            index (int): Position within the selected scale.

        Returns:
            dict: Normalized CHW RGB tensors under ``lr`` and ``gt``, plus the shared
                filename under ``name``.

        Raises:
            ValueError: If decoding fails or either target dimension has the wrong scale.
        """
        row = self.indices[index]
        name = self.names[row]
        lr, gt = (bgr_to_tensor(self.decode_image(side, row)) for side in ("lr", "gt"))
        if gt.shape[-2:] != tuple(side * self.scale for side in lr.shape[-2:]):
            raise ValueError(f"Image size mismatch at scale {self.scale}: {name}")
        return {"lr": lr, "gt": gt, "name": name}


def _initialize_worker(worker_id: int) -> None:
    """Limit each loader worker to one OpenCV thread and one PyTorch thread.

    Args:
        worker_id (int): Worker index supplied by the DataLoader.
    """
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def build_training_data(
    config: Config, device: torch.device, *, rank: int = 0, world_size: int = 1
) -> tuple[DataLoader, dict[str, list[dict]], dict]:
    """Build a sharded training loader and cache full-image pairs by benchmark and shape.

    Args:
        config (Config): Recipe defining the training split, validation benchmarks and batch sizes.
        device (torch.device): Target device for the batches.
        rank (int, optional): Process index within the training group.
        world_size (int, optional): Number of processes sharing a global batch.

    Returns:
        tuple[DataLoader, dict[str, list[dict]], dict]: Training loader, cached benchmark batches and
            identical dataset metadata on every rank.

    Raises:
        ValueError: If the global batch cannot be split evenly or the partition is too small.
    """
    data = config.data
    if not 0 <= rank < world_size or data.batch_size % world_size:
        raise ValueError("Use a valid rank and a global batch_size divisible by world_size")
    train_data = TrainingDataset(config)
    pin = device.type == "cuda"
    sampler: DistributedSampler[dict] = DistributedSampler(train_data, world_size, rank, shuffle=True, seed=config.train.seed, drop_last=True)
    training = DataLoader(
        train_data,
        batch_size=data.batch_size // world_size,
        sampler=sampler,
        num_workers=data.workers,
        persistent_workers=data.workers > 0,
        prefetch_factor=data.prefetch_factor if data.workers else None,
        multiprocessing_context="spawn" if data.workers else None,
        generator=torch.Generator().manual_seed(config.train.seed + rank),
        pin_memory=pin,
        drop_last=True,
        worker_init_fn=_initialize_worker,
    )

    validation: dict[str, list[dict]] = {}
    benchmarks = {}
    for source in config.evaluation.benchmarks:
        dataset = BenchmarkDataset(source, config.model.scale)
        benchmarks[source.name] = {**dataset.metadata, "num_images": len(dataset)}
        # Keep every benchmark on every rank for reductions, even when this rank has no pairs.
        validation[source.name] = []
        groups: dict[torch.Size, list[dict]] = {}
        for index in range(rank, len(dataset), world_size):
            pair = dataset[index]
            groups.setdefault(pair["gt"].shape, []).append(pair)
        for group in groups.values():
            for start in range(0, len(group), data.validation_batch_size):
                batch = default_collate(group[start : start + data.validation_batch_size])
                if pin:
                    batch["gt"] = batch["gt"].pin_memory()
                    batch["lr"] = batch["lr"].pin_memory()
                validation[source.name].append(batch)
    return training, validation, {"train": train_data.metadata, "benchmarks": benchmarks}
