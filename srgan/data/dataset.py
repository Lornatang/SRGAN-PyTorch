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
import re
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.arrow_dataset import Dataset as ArrowDataset
from huggingface_hub import snapshot_download
from torch.utils.data import DataLoader, Dataset

from srgan.config import Config, Source
from srgan.utils.image import to_tensor

from .transforms import crop_patch, downsample

BENCHMARK_SIZES = {"set5": 5, "set14": 14}


def _shards(root: Path, split: str) -> list[Path]:
    """Resolve the Parquet files for one split in shard order.

    Args:
        root (Path): Snapshot directory, optionally containing a data subdirectory.
        split (str): Filename prefix identifying the requested split.

    Returns:
        list[Path]: A single split file or a complete sequence of numbered shards.

    Raises:
        FileNotFoundError: If no Parquet files match the split.
        ValueError: If shard indices or totals disagree, or both layouts are present.
    """
    folder = Path(root, "data")
    if not folder.is_dir():
        folder = root
    paths = sorted(folder.glob(f"{split}-*.parquet"))
    single = Path(folder, f"{split}.parquet")
    if single.is_file() and not paths:
        return [single]
    if not paths:
        raise FileNotFoundError(f"No Parquet shards for split {split!r} in {folder}")
    pattern = re.compile(rf"{re.escape(split)}-(\d+)-of-(\d+)\.parquet")
    for index, path in enumerate(paths):
        match = pattern.fullmatch(path.name)
        if single.exists() or not match or tuple(map(int, match.groups())) != (index, len(paths)):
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
            ValueError: If the source, shard layout, schema, filenames or expected
                ImageNet sample count is invalid.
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
                    allow_patterns=[f"data/{source.split}-*.parquet", f"data/{source.split}.parquet"],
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
            if source.dataset == "ChangyuLiu/ImageNet" and len(self.names) != 4891:
                raise ValueError(f"Expected 4891 ImageNet originals, found {len(self.names)}")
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
        validation (bool): Whether to return deterministic center crops.
    """

    def __init__(self, snapshot: Snapshot, scale: int, patch_size: int, holdout: int, *, validation: bool = False):
        """Select a partition of the source images.

        Args:
            snapshot (Snapshot): Original images and their unique filenames.
            scale (int): Super-resolution factor of 2, 4 or 8.
            patch_size (int): Side length of a training crop in high-resolution pixels.
            holdout (int): Number of originals reserved for validation.
            validation (bool, optional): Select the held-out originals. Defaults to training.

        Raises:
            ValueError: If either partition would be empty.
        """
        order = snapshot.order
        if not 0 < holdout < len(order):
            raise ValueError("holdout must leave images for both training and validation")
        self.indices = order[:holdout] if validation else order[holdout:]
        self.snapshot, self.scale, self.patch_size = snapshot, scale, patch_size
        self.validation = validation

    def __len__(self) -> int:
        """Count the originals assigned to this partition.

        Returns:
            int: Number of available samples.
        """
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        """Crop an original and generate its aligned low-resolution input.

        Args:
            index (int): Position within the training or validation partition.

        Returns:
            dict: Normalized CHW RGB tensors under ``lr`` and ``gt``, plus the source
                filename under ``name``. Only training samples receive random augmentation.
        """
        row = self.indices[index]
        image = self.snapshot.decode("image", row)
        gt = to_tensor(crop_patch(image, None if self.validation else self.patch_size))
        return {"lr": downsample(gt, self.scale), "gt": gt, "name": self.snapshot.names[row]}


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


def training_loaders(config: Config, device: torch.device) -> tuple[DataLoader, DataLoader, dict]:
    """Build training and validation loaders from disjoint sets of originals.

    Args:
        config (Config): Recipe defining the input snapshot, holdout and batch sizes.
        device (torch.device): Destination device used to decide whether to pin host memory.

    Returns:
        tuple[DataLoader, DataLoader, dict]: Shuffled training loader, deterministic
            validation loader and snapshot metadata including held-out filenames.

    Raises:
        ValueError: If the holdout leaves too few images for a complete training batch.
    """
    data = config.data
    snapshot = Snapshot(data.train, paired=False)
    args = (snapshot, config.model.scale, data.patch_size, data.holdout)
    train_data = TrainingDataset(*args)
    validation = TrainingDataset(*args, validation=True)
    if len(train_data) < data.batch_size:
        raise ValueError("Training images must fill at least one batch after reserving holdout")
    training = DataLoader(
        train_data,
        batch_size=data.batch_size,
        shuffle=True,
        num_workers=data.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        worker_init_fn=_init_worker,
    )
    metadata = {**snapshot.metadata, "training_images": len(train_data), "holdout": [snapshot.names[i] for i in validation.indices]}
    return training, DataLoader(validation, batch_size=1), metadata
