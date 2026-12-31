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
import json
import os
from pathlib import Path

from .config import PRETRAINED_DIR
from .utils.files import CHECKSUMS, download_weights

_MODELS = tuple(Path(name).stem for name in CHECKSUMS)


def get_opts(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv (list[str] | None): Arguments without the executable name. Defaults to the process arguments.

    Returns:
        argparse.Namespace: Parsed command and its options.
    """
    parser = argparse.ArgumentParser(prog="srgan", description="Image super-resolution in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    download.add_argument(
        "model",
        choices=[*_MODELS, "all"],
        help="A published model or all nine assets",
    )
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Score the selected benchmarks")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument(
            "--device",
            default="auto",
            help="Device such as cpu or cuda:0. Defaults to auto.",
        )
    for command in (training, evaluation):
        command.add_argument(
            "--config",
            type=Path,
            required=True,
            help="Built-in recipe name (e.g. srgan-x4) or YAML path",
        )
    start = training.add_mutually_exclusive_group()
    start.add_argument(
        "--resume",
        type=Path,
        help="Continue training from last.pt. Defaults to a new run.",
    )
    start.add_argument(
        "--initial-weights",
        type=Path,
        help="Initialize a new run from a weight file. Defaults to the recipe setting.",
    )
    evaluation.add_argument(
        "--weights",
        type=Path,
        help="Weights to evaluate. Defaults to the released model for the selected recipe.",
    )
    evaluation.add_argument(
        "--datasets",
        nargs="+",
        help="Configured benchmark names, Hub IDs or local Parquet snapshots. Defaults to all configured benchmarks.",
    )
    evaluation.add_argument(
        "--lpips",
        action="store_true",
        help="Include RGB LPIPS with the train extra. Disabled by default.",
    )
    evaluation.add_argument(
        "--output",
        type=Path,
        help="Save reconstructed images in this directory. Defaults to scoring only.",
    )
    prediction.add_argument(
        "--weights",
        default=Path(PRETRAINED_DIR, "srgan-x4.pt"),
        type=Path,
        help="Standalone generator (default: srgan-x4.pt)",
    )
    prediction.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Source file or directory",
    )
    prediction.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination file or directory",
    )
    prediction.add_argument(
        "--batch-size",
        default=1,
        type=int,
        help="Maximum folder batch size. Defaults to 1.",
    )
    prediction.add_argument(
        "--tile-size",
        type=int,
        help="Tile side in input pixels. Defaults to full-image inference.",
    )
    prediction.add_argument(
        "--tile-overlap",
        type=int,
        help="Context per edge in input pixels (automatic by default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the selected command.

    Args:
        argv (list[str] | None): Arguments without the executable name. Defaults to the process arguments.
    """
    args = get_opts(argv)
    if args.task == "download":
        for name in _MODELS if args.model == "all" else [args.model]:
            print(download_weights(name))
    elif args.task == "train":
        from .engine.trainer import train

        run = train(args.config, device=args.device, resume=args.resume, initial_weights=args.initial_weights)
        if int(os.environ.get("RANK", "0")) == 0:
            print(run)
    elif args.task == "evaluate":
        from .engine.evaluator import evaluate

        scores = evaluate(args.config, weights=args.weights, device=args.device, output=args.output, datasets=args.datasets, lpips=args.lpips)
        print(json.dumps(scores, indent=2))
    else:
        from .engine.predictor import Predictor

        predictor = Predictor(args.weights, args.device, batch_size=args.batch_size, tile_size=args.tile_size, tile_overlap=args.tile_overlap)
        predictor.predict(args.input, args.output)
        print(args.output)
