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
from pathlib import Path

import pytest


def test_download_verifies_and_reuses_weights(tmp_path, monkeypatch):
    """Keep a verified copy usable when the upstream file disappears.

    Args:
        tmp_path (Path): Isolated artifact root.
        monkeypatch (pytest.MonkeyPatch): Fixture redirecting release requests to local files.
    """
    from srgan import download

    name = "srgan-x4.pt"
    payload = b"test weight bytes"
    source = Path(tmp_path, name)
    source.write_bytes(payload)
    monkeypatch.setattr(download, "RELEASE_URL", tmp_path.as_uri())
    monkeypatch.setitem(download.CHECKSUMS, name, hashlib.sha256(payload).hexdigest())
    monkeypatch.chdir(tmp_path)
    target = download.download_weights("srgan-x4")
    assert target.read_bytes() == payload
    source.unlink()
    assert download.download_weights("srgan-x4") == target


def test_bad_checksum_keeps_destination_clean(tmp_path, monkeypatch):
    """Never publish bytes that fail the embedded release manifest.

    Args:
        tmp_path (Path): Local release and destination.
        monkeypatch (pytest.MonkeyPatch): Fixture redirecting requests to the local release.
    """
    from srgan import download

    monkeypatch.setattr(download, "RELEASE_URL", tmp_path.as_uri())
    monkeypatch.chdir(tmp_path)
    Path(tmp_path, "srgan-x2.pt").write_bytes(b"truncated model")
    with pytest.raises(ValueError, match="Checksum"):
        download.download_weights("srgan-x2")
    assert not Path(tmp_path, "results", "pretrained_models", "srgan-x2.pt").exists()
