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


def resolve_device(name: str) -> torch.device:
    """Resolve automatic selection and validate requested hardware.

    Args:
        name (str): Auto, CPU or a CUDA device string.

    Returns:
        torch.device: A usable PyTorch device.

    Raises:
        ValueError: If the requested device type is unsupported or the CUDA device is unavailable.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            raise ValueError(f"CUDA device unavailable: {name}")
    elif device.type != "cpu":
        raise ValueError(f"Unsupported device: {name}")
    return device
