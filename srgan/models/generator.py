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
from torch import Tensor, nn


class ResidualBlock(nn.Module):
    """Refine low-resolution features with an identity skip connection."""

    def __init__(self, channels: int):
        """Create the residual branch.

        Args:
            channels (int): Number of input and output features.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Add the learned residual.

        Args:
            x (Tensor): Low-resolution features.

        Returns:
            Tensor: Features with the same shape as the input.
        """
        return self.body(x) + x


class Generator(nn.Module):
    """Reconstruct a high-resolution RGB image with sub-pixel convolutions."""

    def __init__(self, scale: int, channels: int = 64, blocks: int = 16):
        """Construct the feature extractor, residual trunk and upsampler.

        Args:
            scale (int): Magnification of 2, 4 or 8.
            channels (int, optional): Width of the low-resolution features. Defaults to ``64``.
            blocks (int, optional): Number of residual blocks. Defaults to ``16``.
        """
        super().__init__()
        if scale not in (2, 4, 8):
            raise ValueError("scale must be 2, 4 or 8")
        self.architecture = dict(scale=scale, channels=channels, blocks=blocks)
        self.head = nn.Sequential(nn.Conv2d(3, channels, 9, padding=4), nn.PReLU())
        self.trunk = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.fusion = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
        self.upsample = nn.Sequential(
            *(nn.Sequential(nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2), nn.PReLU()) for _ in range(scale.bit_length() - 1))
        )
        self.output = nn.Conv2d(channels, 3, 9, padding=4)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Upscale a batch of images.

        Args:
            x (Tensor): Float RGB tensor with shape (N, 3, H, W).

        Returns:
            Tensor: Super-resolved RGB images clamped to [0, 1].
        """
        features = self.head(x)
        fused = features + self.fusion(self.trunk(features))
        return self.output(self.upsample(fused)).clamp_(0, 1)
