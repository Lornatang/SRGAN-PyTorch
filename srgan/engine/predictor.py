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

from srgan.utils.checkpoint import load_weights
from srgan.utils.image import image_paths, read_image, to_bgr, to_tensor, write_image
from srgan.utils.runtime import resolve_device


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
        self.model = load_weights(Path(weights)).to(self.device, dtype=self.dtype)

    @torch.inference_mode()
    def _predict(self, image: torch.Tensor) -> np.ndarray:
        """Run one image through the network.

        Args:
            image (torch.Tensor): Normalized RGB tensor.

        Returns:
            np.ndarray: The reconstructed BGR array.
        """
        batch = image.unsqueeze(0).to(self.device, dtype=self.dtype)
        return to_bgr(self.model(batch)[0])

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
        for path in image_paths(source) if folder else [source]:
            write_image(Path(output, path.name) if folder else output, self._predict(read_image(path)))
