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
from importlib import import_module
from typing import Any

__all__ = ["Config", "load_config", "train", "evaluate", "Predictor"]
_EXPORTS = {
    "Config": ("srgan.config", "Config"),
    "load_config": ("srgan.config", "load_config"),
    "train": ("srgan.engine.trainer", "train"),
    "evaluate": ("srgan.engine.evaluator", "evaluate"),
    "Predictor": ("srgan.engine.predictor", "Predictor"),
}


def __getattr__(name: str) -> Any:
    """Import public API names lazily.

    Args:
        name (str): Requested attribute name.

    Returns:
        Any: Public API object.

    Raises:
        AttributeError: If the name is not exported.
    """
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = _EXPORTS[name]
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
