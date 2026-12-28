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

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from srgan.utils.checkpoint import load_weights
from srgan.utils.image import image_paths, read_image, to_bgr, to_tensor, write_image
from srgan.utils.runtime import resolve_device


def _fuse_conv_bn(model: nn.Module) -> nn.Module:
    """Fuse Conv2d and BatchNorm2d pairs for evaluation.

    Args:
        model (nn.Module): Evaluation-mode network.

    Returns:
        nn.Module: Network with fused Sequential conv-batch blocks.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Sequential):
            fused: list[nn.Module] = []
            children = list(child)
            index = 0
            while index < len(children):
                first = children[index]
                second = children[index + 1] if index + 1 < len(children) else None
                if isinstance(first, nn.Conv2d) and isinstance(second, nn.BatchNorm2d):
                    fused.append(fuse_conv_bn_eval(first, second))
                    index += 2
                else:
                    fused.append(_fuse_conv_bn(first))
                    index += 1
            setattr(model, name, nn.Sequential(*fused))
        else:
            _fuse_conv_bn(child)
    return model


class Predictor:
    """Reuse a loaded generator across images."""

    def __init__(self, weights: str | Path, device: str = "auto", half: bool = False):
        """Select a device and load the generator once.

        Args:
            weights (str | Path): Standalone generator file.
            device (str, optional): Auto, CPU or a CUDA device. Defaults to ``'auto'``.
            half (bool, optional): Run the network in float16 on CUDA. Defaults to ``False``.
        """
        self.device = resolve_device(device)
        if half and self.device.type != "cuda":
            raise ValueError("Half precision prediction requires CUDA")
        self.dtype = torch.float16 if half else torch.float32
        model = _fuse_conv_bn(load_weights(Path(weights)))
        self.model = model.to(self.device, dtype=self.dtype)
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)  # type: ignore[call-overload]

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
        return [to_bgr(image) for image in self.model(batch)]

    def _predict(self, image: torch.Tensor) -> np.ndarray:
        """Run one image through the network.

        Args:
            image (torch.Tensor): Normalized RGB tensor.

        Returns:
            np.ndarray: The reconstructed BGR array.
        """
        return self._predict_batch([image])[0]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Upscale a BGR array.

        Args:
            image (np.ndarray): HWC uint8 array as returned by OpenCV.

        Returns:
            np.ndarray: Upscaled array in the same channel order and type.
        """
        return self._predict(to_tensor(image))

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.
        """
        source, output = Path(source), Path(output)
        folder = source.is_dir()
        if source.resolve() == output.resolve():
            raise ValueError("Choose an output distinct from the input")
        if not folder:
            write_image(output, self._predict(read_image(source)))
            return
        paths = image_paths(source)
        for start in range(0, len(paths), 4):
            chunk = paths[start : start + 4]
            images = [read_image(path) for path in chunk]
            if len(images) > 1 and len({image.shape for image in images}) == 1:
                outputs = self._predict_batch(images)
            else:
                outputs = [self._predict(image) for image in images]
            for path, image in zip(chunk, outputs, strict=True):
                write_image(Path(output, path.name), image)
