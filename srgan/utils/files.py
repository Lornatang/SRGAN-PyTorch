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
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from srgan.config import PRETRAINED_DIR

RELEASE_URL = "https://github.com/Lornatang/srgan/releases/download/v1.0.0"
CHECKSUMS = {
    name: digest
    for digest, name in (line.split() for line in files("srgan").joinpath("SHA256SUMS").read_text(encoding="utf-8").splitlines())
}


@contextmanager
def stage_output_file(path: Path) -> Iterator[Path]:
    """Stage a file on the target volume, discarding incomplete writes.

    Args:
        path (Path): Final location of the artifact.

    Yields:
        Path: Temporary file path to write and verify before leaving the context.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download_weights(model: str) -> Path:
    """Fetch one released model or reuse a verified local file.

    Args:
        model (str): Model stem such as srgan-x4.

    Returns:
        Path: Path to the verified local weights.

    Raises:
        ValueError: If the name is unknown or the contents fail verification.
    """
    name = f"{model}.pt"
    if name not in CHECKSUMS:
        raise ValueError(f"Unknown model: {model}")
    target = Path(PRETRAINED_DIR, name)
    if target.is_file():
        with target.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256")
        if digest.hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"Checksum mismatch: {target}. Move the file aside before retrying.")
        return target
    digest = hashlib.sha256()
    with stage_output_file(target) as temp:
        with urlopen(f"{RELEASE_URL}/{name}", timeout=90) as response, temp.open("wb") as output:
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"Checksum mismatch: {name}")
    return target
