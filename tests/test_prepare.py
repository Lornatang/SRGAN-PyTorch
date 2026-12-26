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
"""Check dataset preparation with files created entirely offline."""

from pathlib import Path

import cv2
import numpy as np


def test_split_includes_trailing_edges(tmp_path: Path):
    """Cover both trailing edges when a step leaves a partial patch.

    Args:
        tmp_path: Empty directory for original and cut images.
    """
    from scripts.split_images import split_images

    source = tmp_path / "source"
    source.mkdir()
    image = np.random.default_rng(0).integers(0, 255, (9, 10, 3), dtype=np.uint8)
    cv2.imwrite(str(source / "example.png"), image)
    output = tmp_path / "patches"
    split_images(source, output, 8, 4)
    files = sorted(output.glob("*.png"))
    assert len(files) == 4
    np.testing.assert_array_equal(cv2.imread(str(files[-1])), image[-8:, -8:])


def test_set5_synthetic_scale_crops_the_right_and_bottom(tmp_path: Path):
    """Make an eightfold pair when the target dimensions are not multiples of eight.

    Args:
        tmp_path: Paired output root.
    """
    from scripts.prepare_set5 import prepare_pairs

    image = np.full((76, 90, 3), 127, dtype=np.uint8)
    prepare_pairs({"scene.png": image}, tmp_path, 8)
    high = cv2.imread(str(tmp_path / "GT/scene.png"))
    low = cv2.imread(str(tmp_path / "LR/scene.png"))
    np.testing.assert_array_equal(high, image[:72, :88])
    assert low.shape == (9, 11, 3)
    assert np.all(low == 127)
