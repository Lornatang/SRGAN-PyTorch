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
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SHARD = re.compile(r"^(?P<split>[^-]+)(?:-\d+-of-\d+)?\.parquet$")
REPO = re.compile(r"^[\w.-]+/[\w.-]+$")
SPLITS = ("train", "test", "validation")


def get_opts(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv (list[str] | None, optional): Optional argument list. Defaults to ``None``.

    Returns:
        argparse.Namespace: Parsed command-line options.
    """
    parser = argparse.ArgumentParser(description="Download and convert Hugging Face datasets for SRGAN")
    parser.add_argument("sources", nargs="+", help="Hugging Face dataset IDs or local snapshot directories")
    parser.add_argument("--download-root", type=Path, default=Path("downloads/hf"))
    parser.add_argument("--output-root", type=Path, default=Path("datasets"))
    parser.add_argument("--split", help="Split override; default prefers train, test, then validation")
    parser.add_argument("--scales", type=int, nargs="+", help="Pair scales to export")
    parser.add_argument("--include", help="Glob passed to hf download --include")
    parser.add_argument("--filter-regex", help="Only keep filenames matching this regex")
    args = parser.parse_args(argv)
    if args.scales and any(scale <= 0 for scale in args.scales):
        parser.error("--scales must contain positive integers")
    return args


def download(repo: str, root: Path, include: str | None) -> Path:
    """Download a dataset snapshot with the Hugging Face CLI.

    Args:
        repo (str): Hugging Face dataset repository ID.
        root (Path): Directory for local snapshots.
        include (str | None): Optional glob passed to hf download --include.

    Returns:
        Path: Local snapshot directory.

    Raises:
        FileNotFoundError: If the hf command is unavailable.
    """
    target = Path(root, repo.split("/")[-1])
    target.parent.mkdir(parents=True, exist_ok=True)
    hf = shutil.which("hf")
    if hf is None:
        candidate = Path(sys.executable).with_name("hf.exe" if os.name == "nt" else "hf")
        if not candidate.is_file():
            raise FileNotFoundError('hf CLI not found; install with: python -m pip install -e ".[data]"')
        hf = str(candidate)
    command = [hf, "download", repo, "--repo-type", "dataset", "--local-dir", str(target)]
    if include:
        command += ["--include", include]
    subprocess.run(command, check=True)
    return target


def resolve(source: str, root: Path, include: str | None) -> Path:
    """Return a local snapshot path, downloading repository IDs first.

    Args:
        source (str): Repository ID or local snapshot path.
        root (Path): Directory for local snapshots.
        include (str | None): Optional glob passed to hf download --include.

    Returns:
        Path: Local snapshot directory.

    Raises:
        FileNotFoundError: If the source is neither a local directory nor a repository ID.
    """
    if Path(source).is_dir():
        return Path(source)
    if REPO.fullmatch(source):
        return download(source, root, include)
    raise FileNotFoundError(f"Snapshot not found: {source}; download it with hf download first")


def parquet_files(snapshot: Path, split: str | None) -> tuple[str, list[Path]]:
    """Select parquet shards for one split from a local snapshot.

    Args:
        snapshot (Path): Local snapshot directory.
        split (str | None): Optional split override.

    Returns:
        tuple[str, list[Path]]: Selected split name and parquet file paths.

    Raises:
        FileNotFoundError: If the snapshot contains no parquet files.
        ValueError: If the selected split does not exist.
    """
    groups: dict[str, list[Path]] = {}
    for path in sorted(snapshot.rglob("*.parquet")):
        if ".cache" in path.relative_to(snapshot).parts:
            continue
        match = SHARD.match(path.name)
        groups.setdefault(match.group("split") if match else path.stem, []).append(path)
    if not groups:
        raise FileNotFoundError(f"No parquet files in {snapshot}; download the snapshot with hf download first")
    chosen = split or next((name for name in SPLITS if name in groups), None)
    if chosen not in groups:
        raise ValueError(f"Split {chosen!r} not found; available: {', '.join(sorted(groups))}")
    return chosen, groups[chosen]


def unique(names: list[str], source: Path) -> None:
    """Reject duplicate output names.

    Args:
        names (list[str]): Planned output names.
        source (Path): Snapshot path for error messages.

    Raises:
        ValueError: If no rows are selected or two names collide.
    """
    if not names:
        raise ValueError(f"No rows selected in {source}")
    seen: set[str] = set()
    for name in names:
        key = name.casefold()
        if key in seen:
            raise ValueError(f"Duplicate image name in {source}: {name}")
        seen.add(key)


def check_destination(output: Path) -> None:
    """Reject a destination that is a file or non-empty directory.

    Args:
        output (Path): Intended dataset directory.

    Raises:
        FileExistsError: If output exists and is not an empty directory.
    """
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Dataset destination is not empty: {output}")


def convert(snapshot: Path, output: Path, args) -> dict:
    """Convert one snapshot into a flat image directory or paired scale directories.

    Args:
        snapshot (Path): Local snapshot directory.
        output (Path): Destination dataset directory.
        args (argparse.Namespace): Parsed command-line options.

    Returns:
        dict: Report with kind, split and count.

    Raises:
        FileExistsError: If the destination is not empty.
        ValueError: If the parquet columns are unsupported.
    """
    import pyarrow.parquet as pq

    check_destination(output)
    split, files = parquet_files(snapshot, args.split)
    columns = set(pq.ParquetFile(files[0]).schema_arrow.names)
    pattern = re.compile(args.filter_regex) if args.filter_regex else None

    if {"filename", "scale", "lr", "gt"} <= columns:
        kind = "pairs"
        meta = [row for path in files for row in pq.ParquetFile(path).read(columns=["filename", "scale"]).to_pylist()]
        keep = [pattern.search(row["filename"]) if pattern else True for row in meta]
        scales = set(args.scales) if args.scales else None
        keep = [bool(flag) and (scales is None or int(row["scale"]) in scales) for flag, row in zip(keep, meta, strict=True)]
        names = [f"x{int(row['scale'])}/{Path(row['filename']).name}" for row, flag in zip(meta, keep, strict=True) if flag]
        unique(names, snapshot)
        payload = ["filename", "scale", "lr", "gt"]
    elif {"filename", "image"} <= columns:
        kind = "images"
        meta = [row for path in files for row in pq.ParquetFile(path).read(columns=["filename"]).to_pylist()]
        keep = [bool(pattern.search(row["filename"])) if pattern else True for row in meta]
        names = [Path(row["filename"]).name for row, flag in zip(meta, keep, strict=True) if flag]
        unique(names, snapshot)
        payload = ["filename", "image"]
    else:
        raise ValueError(f"Unsupported columns in {snapshot}: {', '.join(sorted(columns))}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        index = 0
        count = 0
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=payload):
                for row in batch.to_pylist():
                    selected = keep[index]
                    index += 1
                    if not selected:
                        continue
                    name = Path(row["filename"]).name
                    if kind == "images":
                        Path(staging, name).write_bytes(row["image"]["bytes"])
                        count += 1
                    else:
                        folder = Path(staging, f"x{int(row['scale'])}")
                        for side in ("lr", "gt"):
                            target = Path(folder, side, name)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(row[side]["bytes"])
                        count += 1
        if output.exists():
            output.rmdir()
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"kind": kind, "split": split, "count": count}


def run(opts: argparse.Namespace) -> int:
    """Prepare every requested dataset and report errors.

    Args:
        opts (argparse.Namespace): Parsed command-line options.

    Returns:
        int: Process exit code.
    """
    try:
        for source in opts.sources:
            name = source.split("/")[-1] if REPO.fullmatch(source) else Path(source).name
            output = Path(opts.output_root, name)
            check_destination(output)
            snapshot = resolve(source, opts.download_root, opts.include)
            report = convert(snapshot, output, opts)
            print(f"{name} [{report['split']}]: {report['kind']} {report['count']} -> {output}")
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run(get_opts()))
