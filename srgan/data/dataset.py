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
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.arrow_dataset import Dataset as ArrowDataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from srgan.config import Config, Source
from srgan.utils.image import to_tensor

from .transforms import crop_patch, downsample

BENCHMARK_SIZES = {"set5": 5, "set14": 14}


def _shards(root: Path, split: str) -> list[Path]:
    """Resolve the Parquet files for one split in shard order.

    Args:
        root (Path): Snapshot directory containing a data subdirectory.
        split (str): Filename prefix identifying the requested split.

    Returns:
        list[Path]: Complete sequence of numbered shards.

    Raises:
        FileNotFoundError: If no Parquet files match the split.
        ValueError: If shard indices or totals disagree, or the split is not numbered.
    """
    folder = Path(root, "data")
    if Path(folder, f"{split}.parquet").exists():
        raise ValueError(f"Expected numbered Parquet shards for {split} in {folder}")
    paths = sorted(folder.glob(f"{split}-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Parquet shards for split {split!r} in {folder}")
    for index, path in enumerate(paths):
        if path.name != f"{split}-{index:05d}-of-{len(paths):05d}.parquet":
            raise ValueError(f"Incomplete or inconsistent shard set for {split} at {path}")
    return paths


class Snapshot:
    """Read embedded images from a memory-mapped Hugging Face dataset.

    Attributes:
        rows (ArrowDataset): Arrow-backed dataset for the selected split.
        names (list[str]): Image filenames in the same order as the Arrow rows.
        metadata (dict): Source, resolved revision, split, shard digests and row count.
        order (list[int]): Stable row order for splitting training originals, empty for paired data.
    """

    def __init__(self, source: Source, *, paired: bool):
        """Resolve a snapshot and validate the columns required by the reader.

        Args:
            source (Source): Hub repository or local directory and the split to load.
            paired (bool): Require benchmark pairs when true and training originals otherwise.

        Raises:
            FileNotFoundError: If a local snapshot or the requested split is missing.
            ValueError: If the source, shard layout, schema or filenames are invalid.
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
        paths = _shards(root, source.split)
        images = ["lr", "gt"] if paired else ["image"]
        required = ["filename", *images] + (["scale", "degradation"] if paired else [])
        digests = {}
        for path in paths:
            schema = pq.read_schema(path)
            if missing := set(required).difference(schema.names):
                raise ValueError(f"{path} missing columns: {sorted(missing)}")
            for name in images:
                image = schema.field(name).type
                if not pa.types.is_struct(image) or image.get_field_index("bytes") < 0:
                    raise ValueError(f"Expected embedded {name}.bytes in {path}")
            if paired and not pa.types.is_integer(schema.field("scale").type):
                raise ValueError(f"Expected integer scale in {path}")
            with path.open("rb") as handle:
                digests[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
        self.rows = ArrowDataset.from_parquet([str(p) for p in paths], split=source.split, columns=required)
        self.names = self.rows.data.column("filename").to_pylist()
        if not self.names or any(not isinstance(n, str) or Path(n).name != n or n in ("", "..") or "\\" in n for n in self.names):
            raise ValueError(f"Invalid or empty filename list in {root}")
        self.order: list[int] = []
        if not paired:
            if len(set(n.casefold() for n in self.names)) != len(self.names):
                raise ValueError("Duplicate training image name")
            self.order = sorted(range(len(self.names)), key=lambda i: hashlib.sha256(self.names[i].encode()).digest())
        self.metadata = {"dataset": source.dataset, "revision": revision, "split": source.split, "sha256": digests, "rows": len(self.names)}

    def decode(self, column: str, index: int) -> np.ndarray:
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


class TrainingDataset(Dataset):
    """Sample training or validation patches from the same set of originals.

    Ordering by filename digest keeps the two partitions stable across model
    scales, training seeds and changes to the order of the Parquet rows.

    Attributes:
        indices (list[int]): Snapshot rows assigned to this partition.
        snapshot (Snapshot): Full-resolution originals shared by both partitions.
        scale (int): Factor used to downsample each target.
        patch_size (int): Target side length for random training crops.
        validation (bool): Whether to return cached center crops.
        epoch (torch.Tensor): Epoch counter shared with persistent loader workers.
    """

    def __init__(self, snapshot: Snapshot, scale: int, patch_size: int, holdout: int, *, validation: bool = False, seed: int = 0):
        """Select a partition of the source images.

        Args:
            snapshot (Snapshot): Original images and their unique filenames.
            scale (int): Super-resolution factor of 2, 4 or 8.
            patch_size (int): Side length of a training crop in high-resolution pixels.
            holdout (int): Number of originals reserved for validation.
            validation (bool, optional): Select the held-out originals. Defaults to training.
            seed (int, optional): Base seed for repeatable per-epoch augmentation.

        Raises:
            ValueError: If either partition would be empty.
        """
        order = snapshot.order
        if not 0 < holdout < len(order):
            raise ValueError("holdout must leave images for both training and validation")
        self.indices = order[:holdout] if validation else order[holdout:]
        self.snapshot, self.scale, self.patch_size = snapshot, scale, patch_size
        self.validation = validation
        self.seed = seed
        self.epoch = torch.zeros((), dtype=torch.long)
        self._cache: dict[int, dict] = {}

    def __len__(self) -> int:
        """Count the originals assigned to this partition.

        Returns:
            int: Number of available samples.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        """Return a training crop or a cached validation pair.

        Args:
            index (int): Position within the selected partition.

        Returns:
            dict: Training returns an RGB uint8 target for batched downsampling.
                Validation returns a normalized float32 input and target pair.
        """
        row = self.indices[index]
        if row in self._cache:
            return self._cache[row]
        image = self.snapshot.decode("image", row)
        name = self.snapshot.names[row]
        if not self.validation:
            # Augmentation is independent of worker scheduling and rank assignment.
            rng = random.Random(f"{self.seed}:{int(self.epoch)}:{name}")
            patch = crop_patch(image, self.patch_size, rng=rng)
            return {"gt": to_tensor(patch, normalize=False), "name": name}
        gt = to_tensor(crop_patch(image))
        self._cache[row] = {"lr": downsample(gt, self.scale), "gt": gt, "name": name}
        return self._cache[row]


class PairedDataset(Dataset):
    """Read stored benchmark pairs at one scale without resampling.

    Attributes:
        snapshot (Snapshot): Paired images and benchmark metadata.
        scale (int): Expected ratio between target and input dimensions.
        indices (list[int]): Snapshot rows matching the requested scale.
    """

    def __init__(self, source: Source, scale: int):
        """Select and validate the benchmark rows for one scale.

        Args:
            source (Source): Hub or local snapshot containing the benchmark split.
            scale (int): Upscaling factor to select from the stored pairs.

        Raises:
            ValueError: If the selection is empty, the Set5 or Set14 count is incorrect,
                a filename repeats or the degradation differs from bicubic.
        """
        self.snapshot = Snapshot(source, paired=True)
        self.scale = scale
        rows = self.snapshot.rows.data
        factors = rows.column("scale").to_pylist()
        methods = rows.column("degradation").to_pylist()
        self.indices = [i for i, factor in enumerate(factors) if factor == scale]
        expected = BENCHMARK_SIZES.get(source.name.casefold())
        if not self.indices or (expected and len(self.indices) != expected):
            raise ValueError(f"{source.name} x{scale} expected {expected or 'at least one'} pairs, found {len(self.indices)}")
        if any(methods[i] != "bicubic" for i in self.indices):
            raise ValueError(f"{source.name} x{scale} requires bicubic degradation")
        if len({self.snapshot.names[i].casefold() for i in self.indices}) != len(self.indices):
            raise ValueError(f"Duplicate filename in {source.name} x{scale}")

    def __len__(self) -> int:
        """Count the pairs at the requested scale.

        Returns:
            int: Number of selected benchmark rows.
        """
        return len(self.indices)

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
        name = self.snapshot.names[row]
        lr, gt = (to_tensor(self.snapshot.decode(side, row)) for side in ("lr", "gt"))
        if gt.shape[-2:] != tuple(side * self.scale for side in lr.shape[-2:]):
            raise ValueError(f"Image size mismatch at scale {self.scale}: {name}")
        return {"lr": lr, "gt": gt, "name": name}


def _init_worker(worker_id: int) -> None:
    """Limit each loader worker to one OpenCV thread and one PyTorch thread.

    Args:
        worker_id (int): Worker index supplied by the DataLoader.
    """
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def training_loaders(config: Config, device: torch.device, *, rank: int = 0, world_size: int = 1) -> tuple[DataLoader, DataLoader, dict]:
    """Build a sharded training loader and a size-bucketed holdout loader.

    Args:
        config (Config): Recipe defining the input snapshot, holdout and global batch size.
        device (torch.device): Target device for the batches.
        rank (int, optional): Process index within the training group.
        world_size (int, optional): Number of processes sharing a global batch.

    Returns:
        tuple[DataLoader, DataLoader, dict]: Training and validation loaders plus
            identical dataset metadata on every rank.

    Raises:
        ValueError: If the global batch cannot be split evenly or the partition is too small.
    """
    data = config.data
    if not 0 <= rank < world_size or data.batch_size % world_size:
        raise ValueError("Use a valid rank and a global batch_size divisible by world_size")
    snapshot = Snapshot(data.train, paired=False)
    args = (snapshot, config.model.scale, data.patch_size, data.holdout)
    train_data = TrainingDataset(*args, seed=config.train.seed)
    validation = TrainingDataset(*args, validation=True)
    if len(train_data) < data.batch_size:
        raise ValueError("Training images must fill at least one batch after reserving holdout")

    pin = device.type == "cuda"
    if data.workers:
        train_data.epoch.share_memory_()
    sampler = DistributedSampler(train_data, world_size, rank, shuffle=True, seed=config.train.seed, drop_last=True)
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
        worker_init_fn=_init_worker,
    )

    # Never pad the holdout with duplicates. A rank may have no validation images.
    groups: dict[int, list[int]] = {}
    for index in range(rank, len(validation), world_size):
        side = validation[index]["gt"].size(-1)
        groups.setdefault(side, []).append(index)
    batches = [list(batch) for group in groups.values() for batch in batched(group, data.validation_batch_size)]
    holdout = DataLoader(validation, batch_sampler=batches, pin_memory=pin, generator=torch.Generator())
    metadata = {**snapshot.metadata, "training_images": len(train_data), "holdout": [snapshot.names[i] for i in validation.indices]}
    return training, holdout, metadata
