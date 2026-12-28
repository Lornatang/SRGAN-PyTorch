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

from torch.utils.data import Dataset

from srgan.utils.image import image_paths, read_image

from .degradation import downsample
from .transforms import random_patch


class TrainingDataset(Dataset):
    """Sample one fresh high-resolution patch per original image."""

    def __init__(self, root: Path, scale: int, patch_size: int):
        """Index the training originals.

        Args:
            root (Path): Flat directory of high-resolution images.
            scale (int): Super-resolution factor.
            patch_size (int): Side length of each square target.
        """
        self.paths = image_paths(root)
        self.scale = scale
        self.patch_size = patch_size

    def __len__(self) -> int:
        """Return the number of training originals.

        Returns:
            int: Number of training originals.
        """
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        """Crop and augment an original before creating its low-resolution input.

        Args:
            index (int): Position in the sorted list of originals.

        Returns:
            dict: Aligned RGB tensors and the source file name.
        """
        path = self.paths[index]
        gt = random_patch(read_image(path), self.patch_size)
        return {"lr": downsample(gt, self.scale), "gt": gt, "name": path.name}


class PairedDataset(Dataset):
    """Read fixed evaluation pairs without augmentation or resampling."""

    def __init__(self, root: Path, scale: int):
        """Require one matching target for every input and vice versa.

        Args:
            root (Path): Scale directory containing gt and lr.
            scale (int): Expected ratio of target to input dimensions.
        """
        self.gt_dir = Path(root, "gt")
        self.paths = image_paths(Path(root, "lr"))
        self.scale = scale
        targets = {path.name for path in image_paths(self.gt_dir)}
        unmatched = targets ^ {path.name for path in self.paths}
        if unmatched:
            raise FileNotFoundError(f"Unpaired image in {root}: {min(unmatched)}")

    def __len__(self) -> int:
        """Return the number of image pairs.

        Returns:
            int: Number of image pairs.
        """
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        """Read a pair and verify the spatial scale.

        Args:
            index (int): Position in the sorted input list.

        Returns:
            dict: Normalized RGB tensors and their common file name.
        """
        path = self.paths[index]
        lr = read_image(path)
        gt = read_image(Path(self.gt_dir, path.name))
        if gt.shape[-2:] != tuple(side * self.scale for side in lr.shape[-2:]):
            raise ValueError(f"Image size mismatch at scale {self.scale}: {path.name}")
        return {"lr": lr, "gt": gt, "name": path.name}
