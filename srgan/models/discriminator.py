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
"""Binary classifier used for adversarial training."""

from torch import Tensor, nn


class Discriminator(nn.Module):
    """Classify 96 by 96 RGB crops with four downsampling stages."""

    crop_size = 96

    def __init__(self, channels: int = 64):
        """Construct alternating stride-one and stride-two convolutions.

        Args:
            channels: Width of the first convolution.
        """
        super().__init__()
        self.architecture = dict(channels=channels)
        layers: list[nn.Module] = []
        inputs = 3
        for width in (channels, 2 * channels, 4 * channels, 8 * channels):
            for stride in (1, 2):
                first = not layers
                layers.append(nn.Conv2d(inputs, width, 3, stride, padding=1, bias=first))
                if not first:
                    layers.append(nn.BatchNorm2d(width))
                layers.append(nn.LeakyReLU(0.2, inplace=True))
                inputs = width
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Linear(8 * channels * 6 * 6, 1024), nn.LeakyReLU(0.2, inplace=True), nn.Linear(1024, 1))

    def forward(self, x: Tensor) -> Tensor:
        """Score a batch of real or reconstructed image patches.

        Args:
            x: Batch of RGB crops.

        Returns:
            One raw logit per crop.
        """
        if x.shape[-2:] != (self.crop_size, self.crop_size):
            raise ValueError("Discriminator expects 96x96 crops")
        return self.classifier(self.features(x).flatten(1))
