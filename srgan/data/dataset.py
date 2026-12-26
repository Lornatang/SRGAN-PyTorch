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
"""Load paired validation images or synthesize training inputs on demand."""

from pathlib import Path

from torch.utils.data import Dataset

from srgan.utils.image import image_paths, read_image

from .degradation import downsample


class ImageDataset(Dataset):
    """Pair RGB images by file name or generate bicubic inputs."""

    def __init__(self, gt_dir: Path, scale: int, lr_dir: Path | None = None):
        """Index the available images.

        Args:
            gt_dir: Ground truth directory.
            scale: Super-resolution factor.
            lr_dir: Optional folder of low-resolution images.
        """
        self.gt_dir = Path(gt_dir)
        self.scale = scale
        self.lr_dir = lr_dir
        self.paths = image_paths(Path(lr_dir) if lr_dir else self.gt_dir)
        if lr_dir:
            for path in self.paths:
                target = self.gt_dir / path.name
                if not target.is_file():
                    raise FileNotFoundError(f"Missing matching GT image: {target}")

    def __len__(self) -> int:
        """Return the number of input images."""
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        """Read one aligned pair.

        Args:
            index: Position in the sorted image list.

        Returns:
            Normalized LR and GT tensors and their common file name.
        """
        path = self.paths[index]
        gt = read_image(self.gt_dir / path.name)
        if self.lr_dir:
            lr = read_image(path)
            if gt.shape[-2:] != tuple(side * self.scale for side in lr.shape[-2:]):
                raise ValueError(f"Image size mismatch at scale {self.scale}: {path.name}")
        else:
            lr = downsample(gt, self.scale)
        return {"lr": lr, "gt": gt, "name": path.name}
