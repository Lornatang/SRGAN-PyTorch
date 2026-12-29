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
import hashlib

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import VGG19_Weights, vgg19


class ContentLoss(nn.Module):
    """Measure feature error while retaining gradients to generated pixels.

    Attributes:
        features (nn.Module): Frozen feature extractor shared by both images.
        identity (str): Extractor identifier checked when resuming an experiment.
        mean (torch.Tensor): Broadcastable ImageNet RGB means.
        std (torch.Tensor): Broadcastable ImageNet RGB standard deviations.
    """

    mean: torch.Tensor
    std: torch.Tensor

    def __init__(self, features: nn.Module | None = None):
        """Freeze the feature extractor.

        Args:
            features (nn.Module | None, optional): Custom extractor. Defaults to VGG19 through relu5_4.
        """
        super().__init__()
        if features is None:
            features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:36]
            self.identity = "vgg19.IMAGENET1K_V1.relu5_4"
        else:
            digest = hashlib.sha256(repr(features).encode())
            for name, value in features.state_dict().items():
                digest.update(f"{name} {value.dtype} {value.shape}".encode())
                digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
            self.identity = digest.hexdigest()
        self.features = features.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, sr: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Measure the squared distance after scaling both feature maps by 1/12.75.

        Args:
            sr (torch.Tensor): Generated RGB images in [0, 1].
            gt (torch.Tensor): Reference RGB images in [0, 1].

        Returns:
            torch.Tensor: Scalar feature loss.
        """
        sr_features = self.features((sr - self.mean) / self.std)
        gt_features = self.features((gt - self.mean) / self.std)
        # Scaling the squared distance is equivalent to dividing both maps by 12.75 (Section 3.2).
        return F.mse_loss(sr_features, gt_features) / (12.75**2)
