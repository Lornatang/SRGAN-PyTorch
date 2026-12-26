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
"""Build lossless fixed-size training patches from a local image directory."""

import argparse
from pathlib import Path

import cv2

from srgan.utils.image import image_paths, write_image


def _starts(length: int, size: int, stride: int) -> list[int]:
    """Place the final patch flush with the image edge.

    Args:
        length: Size of the source axis.
        size: Patch width or height.
        stride: Distance between patch starts.

    Returns:
        Sorted coordinates without duplicate edge patches.
    """
    return [*range(0, length - size, stride), length - size]


def split_images(source: Path, output: Path, size: int, stride: int) -> None:
    """Write RGB training patches without overwriting an existing dataset.

    Args:
        source: Directory of high-resolution training images.
        output: New directory for PNG patches.
        size: Square patch side in pixels.
        stride: Distance between neighboring crops.
    """
    if not 0 < stride <= size:
        raise ValueError("Require 0 < stride <= size")
    paths = image_paths(source)
    output.mkdir(parents=True)
    count = 0
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read image: {path}")
        height, width = image.shape[:2]
        if min(height, width) < size:
            continue
        for top in _starts(height, size, stride):
            for left in _starts(width, size, stride):
                count += 1
                write_image(output / f"{count:09d}.png", image[top : top + size, left : left + size])
    if not count:
        raise ValueError("No training images were large enough for the patch size")
    print(f"Wrote {count} patches to {output}")


def main() -> None:
    """Parse image preparation arguments and create training crops."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/train"))
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()
    split_images(args.source, args.output, args.size, args.stride)


if __name__ == "__main__":
    main()
