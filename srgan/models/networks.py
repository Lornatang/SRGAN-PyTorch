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
import torch
from torch import nn


class ResidualBlock(nn.Module):
    """Add a learned residual to the input without changing its shape."""

    def __init__(self, channels: int):
        """Build two normalized convolutions with a PReLU between them.

        Args:
            channels (int): Number of feature channels on both sides of the skip connection.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the residual branch to the input features.

        Args:
            x (torch.Tensor): Input features of shape (N, C, H, W).

        Returns:
            torch.Tensor: Updated features with the same shape as the input.
        """
        return self.body(x) + x


class Generator(nn.Module):
    """Reconstruct high-resolution RGB images with a residual network.

    The output stays unclipped so pixels outside [0, 1] still receive
    reconstruction gradients during training.

    Attributes:
        architecture (dict[str, int]): Scale, channel count and residual block count
            saved with the weights to reconstruct the network.
    """

    def __init__(self, scale: int, channels: int = 64, blocks: int = 16):
        """Build the residual trunk and one upsampling block per doubling of resolution.

        Args:
            scale (int): Spatial upscaling factor applied to both axes.
            channels (int, optional): Width of the feature maps. Defaults to 64.
            blocks (int, optional): Number of residual blocks in the trunk. Defaults to 16.

        Raises:
            ValueError: If the scale is not 2, 4 or 8.
        """
        super().__init__()
        if scale not in (2, 4, 8):
            raise ValueError("scale must be 2, 4 or 8")
        self.architecture = dict(scale=scale, channels=channels, blocks=blocks)
        self.head = nn.Sequential(nn.Conv2d(3, channels, 9, padding=4), nn.PReLU())
        self.trunk = nn.Sequential(*(ResidualBlock(channels) for _ in range(blocks)))
        self.fusion = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels))
        self.upsample = nn.Sequential()
        for _ in range(scale.bit_length() - 1):
            self.upsample.append(nn.Sequential(nn.Conv2d(channels, channels * 4, 3, padding=1), nn.PixelShuffle(2), nn.PReLU()))
        self.output = nn.Conv2d(channels, 3, 9, padding=4)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct a high-resolution RGB batch.

        Args:
            x (torch.Tensor): Low-resolution RGB images of shape (N, 3, H, W) in [0, 1].

        Returns:
            torch.Tensor: Unclipped RGB predictions of shape (N, 3, H * scale, W * scale).
        """
        features = self.head(x)
        fused = features + self.fusion(self.trunk(features))
        return self.output(self.upsample(fused))


class Discriminator(nn.Module):
    """Score image patches with a convolutional discriminator.

    A 96 by 96 crop reaches the classifier at 6 by 6 without pooling.
    Adaptive pooling maps other feature sizes to the same classifier.

    Attributes:
        architecture (dict[str, int]): Initial channel count saved with the weights.
    """

    def __init__(self, channels: int = 64):
        """Construct alternating stride-one and stride-two convolutions.

        Args:
            channels (int, optional): Width of the first convolution. Defaults to ``64``.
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
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(nn.Linear(8 * channels * 6 * 6, 1024), nn.LeakyReLU(0.2, inplace=True), nn.Linear(1024, 1))

    def forward(self, x: torch.Tensor, fake: torch.Tensor | None = None) -> torch.Tensor:
        """Score one batch or a pair of real and generated batches.

        Args:
            x (torch.Tensor): RGB patches in NCHW layout.
            fake (torch.Tensor | None, optional): Generated patches for a discriminator update.

        Returns:
            torch.Tensor: One logit per patch, with the first batch preceding the second.
        """
        # Keep BatchNorm statistics separate while sharing the classifier and DDP forward.
        batches = (x,) if fake is None else (x, fake)
        inputs = []
        for batch in batches:
            features = self.features(batch)
            if features.shape[-2:] != (6, 6):
                features = self.pool(features)
            inputs.append(features.flatten(1))
        return self.classifier(inputs[0] if fake is None else torch.cat(inputs))
