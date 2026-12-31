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
import os

import pytest
import torch

from srgan import evaluate
from srgan.utils.checkpoint import load_weights
from srgan.utils.files import download_weights

pytestmark = pytest.mark.skipif(os.environ.get("SRGAN_RELEASE_TESTS") != "1", reason="Set SRGAN_RELEASE_TESTS=1 for real weights and benchmarks")


@pytest.mark.parametrize("scale", [2, 4, 8], ids=["x2", "x4", "x8"])
def test_released_discriminator_returns_finite_logits(scale: int) -> None:
    """Verify that the published discriminator produces finite logits.

    Args:
        scale (int): Upscaling factor under test.
    """
    model = load_weights(download_weights(f"discriminator-x{scale}"), "discriminator")
    with torch.no_grad():
        assert torch.isfinite(model(torch.zeros(1, 3, 96, 96))).all()


@pytest.mark.parametrize(
    "name,set5,set14,bsd100",
    [
        ("srresnet-x2", (37.77, 0.9585), (33.45, 0.9159), (32.17, 0.8989)),
        ("srgan-x2", (37.71, 0.9581), (33.44, 0.9156), (32.16, 0.8984)),
        ("srresnet-x4", (32.16, 0.8938), (28.59, 0.7804), (27.56, 0.7343)),
        ("srgan-x4", (30.67, 0.8626), (27.13, 0.7313), (26.22, 0.6842)),
        ("srresnet-x8", (26.95, 0.7711), (24.97, 0.6368), (24.80, 0.5929)),
        ("srgan-x8", (26.87, 0.7607), (24.93, 0.6299), (24.77, 0.5868)),
    ],
)
def test_released_generator_matches_benchmark_scores(
    name: str, set5: tuple[float, float], set14: tuple[float, float], bsd100: tuple[float, float]
) -> None:
    """Compare the published generator's image counts and scores with the release results.

    Args:
        name (str): Generator name shared by its recipe and released weights.
        set5 (tuple[float, float]): Expected PSNR and SSIM on Set5.
        set14 (tuple[float, float]): Expected PSNR and SSIM on Set14.
        bsd100 (tuple[float, float]): Expected PSNR and SSIM on BSD100.
    """
    result = evaluate(name, download_weights(name))
    for dataset, count, expected in (("Set5", 5, set5), ("Set14", 14, set14), ("BSD100", 100, bsd100)):
        actual = result["datasets"][dataset]
        assert actual["num_images"] == count
        assert actual["psnr"] == pytest.approx(expected[0], abs=0.006)
        assert actual["ssim"] == pytest.approx(expected[1], abs=0.00006)
