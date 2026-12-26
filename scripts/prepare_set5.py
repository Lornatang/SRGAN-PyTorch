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
"""Prepare Set5 from verified image archives, generating the missing x8 inputs."""

import argparse
import hashlib
import io
import tarfile
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from srgan.data.degradation import downsample
from srgan.utils.image import to_bgr, to_tensor, write_image

SOURCE = "https://huggingface.co/datasets/eugenesiow/Set5/resolve/main/data"
CHECKSUMS = {
    "HR": "260fc447296333f6c2716bcd65513968c33b666f21a905537ee3330c51a1945b",
    "LR_x2": "a4337dd3c9b0898a5c91013261b9dbdba80d53e27ff79ecf19d9f6585302c1e0",
    "LR_x4": "a1dc849c67618f6d762348f237142612fe1b966c4b29b3a36382585703cd8ee0",
}


def read_archive(key: str, archives: Path | None) -> dict[str, np.ndarray]:
    """Verify a Set5 archive before decoding its PNG images in memory.

    Args:
        key: Resolution identifier in the checksum table.
        archives: Optional directory of previously downloaded archives.

    Returns:
        OpenCV images indexed by file name.
    """
    name = f"Set5_{key}.tar.gz"
    if archives:
        content = (archives / name).read_bytes()
    else:
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != CHECKSUMS[key]:
        raise ValueError(f"Checksum mismatch: {name}")
    images = {}
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:gz") as archive:
        for member in archive:
            if member.isfile() and member.name.endswith(".png"):
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError(f"Unreadable member: {member.name}")
                data = np.frombuffer(stream.read(), np.uint8)
                images[Path(member.name).name] = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return images


def prepare_pairs(targets: dict[str, np.ndarray], output: Path, scale: int, sources: dict[str, np.ndarray] | None = None) -> None:
    """Write an aligned Set5 split at a single magnification.

    Args:
        targets: High-resolution images in BGR format.
        output: Empty directory for LR and GT subdirectories.
        scale: Super-resolution factor.
        sources: Published low-resolution images or None for bicubic degradation.
    """
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Dataset destination contains files: {output}")
    for name, image in targets.items():
        height, width = image.shape[:2]
        target = image[: height // scale * scale, : width // scale * scale]
        if sources is None:
            reduced = downsample(to_tensor(target), scale)
            source = to_bgr((reduced * 255).round() / 255)
        else:
            source = sources[name]
        write_image(output / "GT" / name, target)
        write_image(output / "LR" / name, source)


def main() -> None:
    """Create the three evaluation datasets in a fresh directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/Set5"))
    parser.add_argument("--archives", type=Path, help="Local directory containing the three Set5 tarballs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    targets = read_archive("HR", args.archives)
    inputs = {scale: read_archive(f"LR_x{scale}", args.archives) for scale in (2, 4)}
    for scale in (2, 4, 8):
        prepare_pairs(targets, args.output / f"X{scale}", scale, inputs.get(scale))
    print(f"Prepared Set5 at {args.output}")


if __name__ == "__main__":
    main()
