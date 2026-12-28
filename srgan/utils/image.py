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
import torch
from torch import Tensor

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


def image_paths(directory: Path) -> list[Path]:
    """List image files in a deterministic order.

    Args:
        directory (Path): Folder containing the images.

    Returns:
        list[Path]: Sorted image paths.
    """
    paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"Image directory is empty: {directory}")
    return paths


def to_tensor(bgr: np.ndarray) -> Tensor:
    """Convert an OpenCV image to a tensor.

    Args:
        bgr (np.ndarray): Unsigned 8-bit HWC image in BGR order.

    Returns:
        Tensor: Float RGB image in CHW order, scaled to [0, 1].
    """
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR image")
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


def read_image(path: Path) -> Tensor:
    """Load a color image.

    Args:
        path (Path): Image file to decode.

    Returns:
        Tensor: A normalized RGB tensor.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return to_tensor(image)


def to_bgr(image: Tensor) -> np.ndarray:
    """Convert normalized RGB to a writable image.

    Args:
        image (Tensor): A single CHW tensor.

    Returns:
        np.ndarray: An 8-bit HWC array in BGR order.
    """
    rgb = image.detach().permute(1, 2, 0).float().mul(255).clamp(0, 255).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_image(path: Path, bgr: np.ndarray) -> None:
    """Save an image and report encoder failures.

    Args:
        path (Path): Destination including the file extension.
        bgr (np.ndarray): OpenCV image.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Cannot write image: {path}")
