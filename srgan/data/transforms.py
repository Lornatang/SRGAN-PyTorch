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
import random

from torch import Tensor
from torch.nn import functional as F


def random_patch(image: Tensor, size: int) -> Tensor:
    """Sample a square crop with a random rotation and optional flip.

    Args:
        image (Tensor): Normalized RGB tensor in CHW order.
        size (int): Target patch height and width.

    Returns:
        Tensor: An augmented patch, extending edge pixels on undersized axes.
    """
    height, width = image.shape[-2:]
    if min(height, width) < size:
        image = F.pad(image, (0, max(0, size - width), 0, max(0, size - height)), mode="replicate")
    top = random.randint(0, image.shape[-2] - size)
    left = random.randint(0, image.shape[-1] - size)
    patch = image[:, top : top + size, left : left + size]
    patch = patch.rot90(random.randrange(4), (-2, -1))
    return patch.flip(-1) if random.random() < 0.5 else patch
