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
"""Train, evaluate and apply super-resolution models."""

import sys

if sys.version_info[:2] not in {(3, 12), (3, 13)}:
    raise ImportError(f"SRGAN-PyTorch requires Python 3.12 or 3.13. Found Python {sys.version_info.major}.{sys.version_info.minor}.")

from .config import Config, load_config
from .engine.evaluator import evaluate
from .engine.predictor import Predictor
from .engine.trainer import train

__all__ = ["Config", "load_config", "train", "evaluate", "Predictor"]
