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
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext

import torch
import torch.distributed as dist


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


@contextmanager
def training_device(name: str) -> Iterator[torch.device]:
    """Select a local device and own only process groups started here.

    Args:
        name (str): Requested device. Under torchrun each CUDA process uses LOCAL_RANK.

    Yields:
        torch.device: Device bound to the current training process.

    Raises:
        ValueError: If the requested CUDA index conflicts with the local rank.
    """
    device = resolve_device(name)
    initialized = dist.is_initialized()
    world_size = dist.get_world_size() if initialized else int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and device.type == "cuda":
        local_rank = int(os.environ["LOCAL_RANK"]) if "LOCAL_RANK" in os.environ else torch.cuda.current_device()
        if device.index is not None and device.index != local_rank:
            raise ValueError("Use --device cuda with torchrun to select the GPU for each local rank")
        device = resolve_device(f"cuda:{local_rank}")
    own_group = world_size > 1 and not initialized
    context = torch.cuda.device(device) if device.type == "cuda" else nullcontext()
    with context:
        if own_group:
            dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        try:
            yield device
        finally:
            if own_group:
                dist.destroy_process_group()
