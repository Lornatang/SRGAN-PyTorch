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
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def png(size: tuple[int, int], color: tuple[int, int, int]) -> bytes:
    """Encode a solid PNG image.

    Args:
        size (tuple[int, int]): Width and height.
        color (tuple[int, int, int]): RGB tuple.

    Returns:
        bytes: Encoded PNG bytes.
    """
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def cell(data: bytes) -> dict:
    """Build a parquet Image cell.

    Args:
        data (bytes): Encoded image bytes.

    Returns:
        dict: Mapping with bytes and path fields.
    """
    return {"bytes": data, "path": None}


def write(path: Path, rows: list[dict]) -> None:
    """Write rows as a parquet shard.

    Args:
        path (Path): Parquet file path.
        rows (list[dict]): Row dictionaries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def cli(argv: list[str]) -> int:
    """Run the script entry point with explicit arguments.

    Args:
        argv (list[str]): Command-line arguments.

    Returns:
        int: Process exit code.
    """
    from scripts.prepare_hf_datasets import get_opts, run

    return run(get_opts(argv))


def test_images_filters_rows_and_feeds_training_dataset(tmp_path, capsys):
    """Export DIV2K HR rows and read the result with TrainingDataset.

    Args:
        tmp_path (Path): Temporary directory.
        capsys (pytest.CaptureFixture): Output capture fixture.
    """
    from srgan.data import TrainingDataset

    snapshot = Path(tmp_path, "DIV2K")
    rows = [
        {"filename": "DIV2K_train_HR/0001.png", "image": cell(png((32, 32), (255, 0, 0)))},
        {"filename": "DIV2K_train_LR_bicubic/X2/0001x2.png", "image": cell(b"lr")},
        {"filename": "DIV2K_train_HR/0002.png", "image": cell(png((32, 32), (0, 255, 0)))},
    ]
    write(Path(snapshot, "data", "train-00000-of-00001.parquet"), rows)
    write(Path(snapshot, "data", "validation-00000-of-00001.parquet"), [{"filename": "DIV2K_valid_HR/0897.png", "image": cell(b"valid")}])
    root = Path(tmp_path, "datasets")
    options = [str(snapshot), "--output-root", str(root), "--split", "train", "--filter-regex", "_HR/"]
    assert cli(options) == 0
    assert "DIV2K [train]: images 2" in capsys.readouterr().out
    output = Path(root, "DIV2K")
    assert sorted(path.name for path in output.iterdir()) == ["0001.png", "0002.png"]
    assert Path(output, "0001.png").read_bytes() == rows[0]["image"]["bytes"]
    dataset = TrainingDataset(output, scale=4, patch_size=32)
    assert len(dataset) == 2 and dataset[0]["lr"].shape == (3, 8, 8)


def test_multi_shard_auto_split_and_default_preference(tmp_path, capsys):
    """Merge shards and prefer train when multiple splits exist.

    Args:
        tmp_path (Path): Temporary directory.
        capsys (pytest.CaptureFixture): Output capture fixture.
    """
    snapshot = Path(tmp_path, "mixed")
    rows = [
        {"filename": "a.png", "image": cell(png((32, 32), (1, 2, 3)))},
        {"filename": "b.png", "image": cell(png((32, 32), (4, 5, 6)))},
    ]
    write(Path(snapshot, "data", "train-00000-of-00002.parquet"), rows[:1])
    write(Path(snapshot, "data", "train-00001-of-00002.parquet"), rows[1:])
    write(Path(snapshot, "data", "validation-00000-of-00001.parquet"), [{"filename": "c.png", "image": cell(b"c")}])
    assert cli([str(snapshot), "--output-root", str(Path(tmp_path, "out"))]) == 0
    assert "mixed [train]: images 2" in capsys.readouterr().out
    assert sorted(path.name for path in Path(tmp_path, "out", "mixed").iterdir()) == ["a.png", "b.png"]


def test_pairs_scale_filter_and_paired_dataset(tmp_path, capsys):
    """Export paired rows under x{scale}/lr and x{scale}/gt.

    Args:
        tmp_path (Path): Temporary directory.
        capsys (pytest.CaptureFixture): Output capture fixture.
    """
    from srgan.data import PairedDataset

    snapshot = Path(tmp_path, "Set5")
    rows = [
        {"filename": "baby.png", "scale": 2, "lr": cell(png((32, 32), (0, 0, 0))), "gt": cell(png((64, 64), (255, 0, 0)))},
        {"filename": "baby.png", "scale": 4, "lr": cell(png((16, 16), (0, 0, 0))), "gt": cell(png((64, 64), (0, 255, 0)))},
        {"filename": "bird.png", "scale": 4, "lr": cell(png((16, 16), (0, 0, 0))), "gt": cell(png((64, 64), (0, 0, 255)))},
    ]
    write(Path(snapshot, "data", "test-00000-of-00001.parquet"), rows)
    root = Path(tmp_path, "out")
    assert cli([str(snapshot), "--output-root", str(root)]) == 0
    assert "Set5 [test]: pairs 3" in capsys.readouterr().out
    output = Path(root, "Set5")
    assert Path(output, "x2", "lr", "baby.png").read_bytes() == rows[0]["lr"]["bytes"]
    assert Path(output, "x2", "gt", "baby.png").read_bytes() == rows[0]["gt"]["bytes"]
    dataset = PairedDataset(Path(output, "x4"), scale=4)
    assert len(dataset) == 2 and dataset[0]["gt"].shape == (3, 64, 64)


def test_scale_filter_and_errors(tmp_path, capsys):
    """Filter scales and reject duplicates, occupied outputs and bad schema.

    Args:
        tmp_path (Path): Temporary directory.
        capsys (pytest.CaptureFixture): Output capture fixture.
    """
    snapshot = Path(tmp_path, "Set5")
    rows = [
        {"filename": "baby.png", "scale": 2, "lr": cell(b"a"), "gt": cell(b"b")},
        {"filename": "baby.png", "scale": 4, "lr": cell(b"c"), "gt": cell(b"d")},
    ]
    write(Path(snapshot, "data", "test-00000-of-00001.parquet"), rows)
    root = Path(tmp_path, "out")
    assert cli([str(snapshot), "--output-root", str(root), "--scales", "4"]) == 0
    assert sorted(path.name for path in Path(root, "Set5").iterdir()) == ["x4"]
    assert cli([str(snapshot), "--output-root", str(root), "--scales", "4"]) == 1
    assert "not empty" in capsys.readouterr().err
    dup = Path(tmp_path, "dup")
    bad_rows = [{"filename": "a/x.png", "image": cell(b"1")}, {"filename": "b/x.png", "image": cell(b"2")}]
    write(Path(dup, "data", "train-00000-of-00001.parquet"), bad_rows)
    assert cli([str(dup), "--output-root", str(Path(tmp_path, "dup-out"))]) == 1
    assert "Duplicate image name" in capsys.readouterr().err
    bad = Path(tmp_path, "bad")
    write(Path(bad, "data", "train-00000-of-00001.parquet"), [{"foo": "bar"}])
    assert cli([str(bad), "--output-root", str(Path(tmp_path, "bad-out"))]) == 1
    assert "Unsupported columns" in capsys.readouterr().err


def test_hf_download_command(tmp_path, monkeypatch):
    """Invoke hf download with an optional include pattern.

    Args:
        tmp_path (Path): Temporary directory.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
    """
    from scripts import prepare_hf_datasets as script

    calls = []
    monkeypatch.setattr(script.shutil, "which", lambda name: "hf")
    monkeypatch.setattr(script.subprocess, "run", lambda command, check: calls.append((command, check)))
    target = script.download("org/repo", tmp_path, "data/train-*.parquet")
    assert target == Path(tmp_path, "repo")
    assert calls[0][0][:5] == ["hf", "download", "org/repo", "--repo-type", "dataset"]
    assert calls[0][0][-2:] == ["--include", "data/train-*.parquet"]
    calls.clear()
    script.download("org/repo", tmp_path, None)
    assert "--include" not in calls[0][0]


def test_main_downloads_and_places_train_and_validation(tmp_path, monkeypatch, capsys):
    """One command downloads repository IDs and exports both schemas.

    Args:
        tmp_path (Path): Temporary directory.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
        capsys (pytest.CaptureFixture): Output capture fixture.
    """
    from scripts import prepare_hf_datasets as script

    requested = []

    def fake_download(repo_id, root, include):
        """Write a synthetic snapshot in place of hf download.

        Args:
            repo_id (str): Repository ID.
            root (Path): Download root.
            include (str | None): Unused include pattern.

        Returns:
            Path: Local snapshot directory.
        """
        requested.append(repo_id)
        target = Path(root, repo_id.split("/")[-1])
        if repo_id == "org/train":
            rows = [{"filename": "a.JPEG", "image": cell(png((32, 32), (1, 2, 3)))}]
            write(Path(target, "data", "validation-00000-of-00003.parquet"), rows)
        else:
            rows = [{"filename": "a.png", "scale": 4, "lr": cell(png((16, 16), (0, 0, 0))), "gt": cell(png((64, 64), (1, 2, 3)))}]
            write(Path(target, "data", "test-00000-of-00001.parquet"), rows)
        return target

    monkeypatch.setattr(script, "download", fake_download)
    argv = ["org/train", "org/val", "--download-root", str(Path(tmp_path, "dl")), "--output-root", str(Path(tmp_path, "out"))]
    opts = script.get_opts(argv)
    assert script.run(opts) == 0
    out = capsys.readouterr().out
    assert requested == ["org/train", "org/val"]
    assert "train [validation]: images 1" in out and "val [test]: pairs 1" in out
    assert Path(tmp_path, "out", "train", "a.JPEG").is_file()
    assert Path(tmp_path, "out", "val", "x4", "lr", "a.png").is_file()
    assert Path(tmp_path, "out", "val", "x4", "gt", "a.png").is_file()


def test_main_checks_destination_before_download(tmp_path, monkeypatch, capsys):
    """Reject an occupied destination before resolving repository IDs.

    Args:
        tmp_path (Path): Temporary output root.
        monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
        capsys (pytest.CaptureFixture): Output capture fixture.
    """
    from scripts import prepare_hf_datasets as script

    occupied = Path(tmp_path, "Set5")
    occupied.mkdir()
    Path(occupied, "keep.txt").write_text("keep")

    def fail(*args, **kwargs):
        """Fail if resolution is attempted."""
        raise AssertionError("resolve should not run")

    monkeypatch.setattr(script, "resolve", fail)
    assert script.run(script.get_opts(["org/Set5", "--output-root", str(tmp_path)])) == 1
    assert "not empty" in capsys.readouterr().err
