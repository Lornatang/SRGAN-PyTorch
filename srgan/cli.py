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


def main(argv: list[str] | None = None) -> None:
    """Parse command-line arguments and dispatch the selected task.

    Args:
        argv (list[str] | None, optional): Arguments without the executable name.
            Defaults to the arguments supplied to the current process.

    Raises:
        SystemExit: If the user requests help or supplies invalid command-line arguments.
    """
    parser = argparse.ArgumentParser(prog="srgan", description="Image super-resolution in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    models = [Path(name).stem for name in CHECKSUMS]
    download.add_argument("model", choices=[*models, "all"], help="A published model or all nine assets")
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Score the selected benchmarks")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="auto", help="auto, cpu or a CUDA device such as cuda:0")
    for command in (training, evaluation):
        command.add_argument("--config", type=Path, required=True, help="Built-in recipe name (e.g. srgan-x4) or YAML path")
    start = training.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="Continue a run from last.pt")
    start.add_argument("--initial-weights", type=Path, help="Start SRGAN from an SRResNet generator.pt")
    evaluation.add_argument("--weights", type=Path, help="Override the recipe's published generator")
    evaluation.add_argument("--datasets", nargs="+", help="Configured benchmark names, Hub IDs or local Parquet snapshots")
    evaluation.add_argument("--lpips", action="store_true", help="Include full RGB LPIPS (requires train extra)")
    evaluation.add_argument("--output", type=Path, help="Save predictions in one subdirectory per dataset")
    prediction.add_argument("--weights", type=Path, default=Path(PRETRAINED_DIR, "srgan-x4.pt"), help="Standalone generator (default: srgan-x4.pt)")
    prediction.add_argument("--input", type=Path, required=True, help="Source file or directory")
    prediction.add_argument("--output", type=Path, required=True, help="Destination file or directory")
    prediction.add_argument("--batch-size", type=int, default=1, help="Maximum folder batch size")
    prediction.add_argument("--tile-size", type=int, help="Tile width and height in input pixels")
    prediction.add_argument("--tile-overlap", type=int, help="Context per edge in input pixels (automatic by default)")
    args = parser.parse_args(argv)
    if args.task == "download":
        for name in models if args.model == "all" else [args.model]:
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
