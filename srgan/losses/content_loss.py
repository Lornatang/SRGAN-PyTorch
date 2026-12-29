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
from torch.nn import functional as F
from torchvision.models import VGG19_Weights, vgg19
from torchvision.transforms import Normalize


class ContentLoss(nn.Module):
    """Measure feature error while retaining gradients to generated pixels.

    Attributes:
        features (nn.Module): Frozen feature extractor shared by both images.
        normalize (Normalize): Channel normalization using ImageNet statistics.
    """

    def __init__(self, features: nn.Module | None = None):
        """Freeze the feature extractor.

        Args:
            features (nn.Module | None, optional): Custom extractor. Defaults to VGG19 through conv5_4 before ReLU.
        """
        super().__init__()
        if features is None:
            features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:35]
        self.features = features.eval().requires_grad_(False)
        self.normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def forward(self, sr: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Compute the mean squared error between feature maps.

        Args:
            sr (torch.Tensor): Generated RGB images in [0, 1].
            gt (torch.Tensor): Reference RGB images in [0, 1].

        Returns:
            torch.Tensor: Scalar feature loss.
        """
        return F.mse_loss(self.features(self.normalize(sr)), self.features(self.normalize(gt)))
