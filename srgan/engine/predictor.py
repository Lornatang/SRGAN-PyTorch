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
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from srgan.utils.checkpoint import load_weights
from srgan.utils.image import to_bgr, to_tensor, write_image
from srgan.utils.runtime import resolve_device

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


class Predictor:
    """Reuse a generator for OpenCV arrays, single files and image folders.

    Attributes:
        model (nn.Module): Fused generator in evaluation mode.
        device (torch.device): Device used for inference.
        dtype (torch.dtype): Floating-point type used by the network.
        scale (int): Magnification factor read from the generator weights.
        batch_size (int): Maximum number of folder images considered for one batch.
        tile_size (int | None): Tile side length in input pixels, or None for full images.
        tile_overlap (int): Number of context pixels included on each tile edge.
    """

    def __init__(
        self,
        weights: str | Path,
        device: str = "auto",
        half: bool = False,
        *,
        batch_size: int = 1,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ):
        """Load and fuse the generator for full-image or tiled prediction.

        Args:
            weights (str | Path): Standalone generator weight file.
            device (str, optional): CPU, CUDA device or automatic device selection.
            half (bool, optional): Use float16 inference on CUDA.
            batch_size (int, optional): Maximum folder batch size. Tiled inference
                processes one image at a time.
            tile_size (int | None, optional): Side length of the tile interior in input
                pixels. Omit for full-image inference.
            tile_overlap (int | None, optional): Additional input pixels per edge.
                Defaults to a margin based on the number of residual blocks.

        Raises:
            ValueError: If the device or tiling settings are invalid, the batch size
                is not positive or half precision is requested without CUDA.
        """
        if type(batch_size) is not int or batch_size < 1 or (tile_size is not None and (type(tile_size) is not int or tile_size < 1)):
            raise ValueError("batch_size and tile_size must be positive integers")
        if tile_overlap is not None and (tile_size is None or type(tile_overlap) is not int or tile_overlap < 0):
            raise ValueError("tile_overlap requires tile_size and a non-negative integer")
        self.batch_size = batch_size
        self.tile_size = tile_size
        self.device = resolve_device(device)
        if half and self.device.type != "cuda":
            raise ValueError("Half precision prediction requires CUDA")
        self.dtype = torch.float16 if half else torch.float32
        generator = load_weights(Path(weights))
        self.scale = generator.architecture["scale"]
        # Two 3x3 convolutions per block plus a conservative bound for head, fusion, upsampling and output.
        self.tile_overlap = tile_overlap if tile_overlap is not None else 2 * generator.architecture["blocks"] + 8
        # Fuse from right to left so deleting a normalization layer preserves earlier indices.
        for block in generator.modules():
            if not isinstance(block, nn.Sequential):
                continue
            for index in range(len(block) - 1, 0, -1):
                conv, norm = block[index - 1], block[index]
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    block[index - 1] = fuse_conv_bn_eval(conv, norm)
                    del block[index]
        self.model = generator.to(self.device, dtype=self.dtype)
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def _predict_batch(self, images: list[torch.Tensor]) -> list[np.ndarray]:
        """Run a batch of same-sized images through the network.

        Args:
            images (list[torch.Tensor]): Normalized RGB tensors with equal shape.

        Returns:
            list[np.ndarray]: Reconstructed BGR arrays.
        """
        batch = torch.stack(images).to(self.device, dtype=self.dtype)
        if self.device.type == "cuda":
            batch = batch.contiguous(memory_format=torch.channels_last)
        return [to_bgr(image) for image in self.model(batch).clamp_(0, 1)]

    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale one image, using overlapping tiles when configured.

        Args:
            image (np.ndarray | Path): HWC uint8 BGR array or path to an image file.

        Returns:
            np.ndarray: Upscaled uint8 image in BGR order.

        Raises:
            ValueError: If the image cannot be decoded or is not an 8-bit BGR image.
        """
        tensor = to_tensor(image)
        height, width = tensor.shape[-2:]
        size, margin, scale = self.tile_size, self.tile_overlap, self.scale
        if size is None or max(height, width) <= size:
            return self._predict_batch([tensor])[0]
        # Keep only the center of each padded tile. Stitch on the CPU to bound GPU memory.
        result = np.empty((height * scale, width * scale, 3), dtype=np.uint8)
        for y in range(0, height, size):
            for x in range(0, width, size):
                top, left = max(0, y - margin), max(0, x - margin)
                bottom, right = min(height, y + size), min(width, x + size)
                tile = tensor[:, top : bottom + margin, left : right + margin]
                sr = self._predict_batch([tile])[0]
                result[y * scale : bottom * scale, x * scale : right * scale] = sr[
                    (y - top) * scale : (bottom - top) * scale, (x - left) * scale : (right - left) * scale
                ]
        return result

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.

        Raises:
            ValueError: If the source and output resolve to the same path, the input
                folder contains no supported files or an image cannot be read.
            OSError: If the output cannot be written.
        """
        source, output = Path(source), Path(output)
        if source.resolve() == output.resolve():
            raise ValueError("Choose an output distinct from the input")
        if not source.is_dir():
            write_image(output, self(source))
            return

        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Image directory is empty: {source}")
        if self.tile_size is not None or self.batch_size == 1:
            for path in paths:
                write_image(Path(output, path.name), self(path))
            return

        for batch in batched(paths, self.batch_size):
            groups: dict[torch.Size, list[tuple[Path, torch.Tensor]]] = {}
            for path in batch:
                tensor = to_tensor(path)
                groups.setdefault(tensor.shape, []).append((path, tensor))
            for group in groups.values():
                outputs = self._predict_batch([tensor for _, tensor in group])
                for (path, _), result in zip(group, outputs, strict=True):
                    write_image(Path(output, path.name), result)
