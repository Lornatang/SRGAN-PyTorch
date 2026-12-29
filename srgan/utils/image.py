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


def to_tensor(bgr: np.ndarray | Path) -> torch.Tensor:
    """Convert a BGR array or image file to a normalized RGB tensor.

    Args:
        bgr (np.ndarray | Path): Unsigned 8-bit HWC image in BGR order or a path to decode.

    Returns:
        torch.Tensor: Float RGB image in CHW order, scaled to [0, 1].

    Raises:
        ValueError: If OpenCV cannot decode the file or the input is not an
            8-bit HWC image with three channels.
    """
    if isinstance(bgr, Path):
        image = cv2.imread(str(bgr), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {bgr}")
        bgr = image
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected an 8-bit BGR image")
    return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


def to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert a normalized RGB tensor to an OpenCV image.

    Args:
        image (torch.Tensor): A single RGB image of shape (3, H, W).

    Returns:
        np.ndarray: An HWC array in BGR order, rounded and clipped to [0, 255] as uint8.
    """
    rgb = image.detach().permute(1, 2, 0).float().mul(255).round().clamp(0, 255).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def write_image(path: Path, bgr: np.ndarray) -> None:
    """Save an image and report encoder failures.

    Args:
        path (Path): Destination including the file extension.
        bgr (np.ndarray): OpenCV image.

    Raises:
        OSError: If the parent directory cannot be created or OpenCV reports a failed write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"Cannot write image: {path}")
