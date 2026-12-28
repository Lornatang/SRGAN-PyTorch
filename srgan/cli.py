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
from pathlib import Path

from srgan import Predictor, evaluate, train

from .config import PRETRAINED_DIR
from .download import CHECKSUMS, download_weights


def main(argv: list[str] | None = None) -> None:
    """Parse a task and call the same API available to Python users.

    Args:
        argv (list[str] | None, optional): Optional list of arguments, defaulting to the process arguments. Defaults to ``None``.
    """
    parser = argparse.ArgumentParser(prog="srgan", description="Image super-resolution in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    models = [Path(name).stem for name in CHECKSUMS]
    download.add_argument("model", choices=[*models, "all"], help="A published model or all nine assets")
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Measure PSNR and SSIM across the configured validation datasets")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="auto", help="auto, cpu or a CUDA device such as cuda:0")
    for command in (training, evaluation):
        command.add_argument("--config", type=Path, required=True, help="YAML recipe")
    training.add_argument("--resume", type=Path, help="Continue a run from last.pt")
    evaluation.add_argument("--weights", type=Path, help="Override the recipe's published generator")
    evaluation.add_argument("--output", type=Path, help="Save predictions in one subdirectory per dataset")
    prediction.add_argument("--weights", type=Path, default=Path(PRETRAINED_DIR, "srgan-x4.pt"), help="Standalone generator (default: srgan-x4.pt)")
    prediction.add_argument("--input", type=Path, required=True, help="Source file or directory")
    prediction.add_argument("--output", type=Path, required=True, help="Destination file or directory")
    prediction.add_argument("--half", action="store_true", help="Use float16 on CUDA")
    args = parser.parse_args(argv)
    if args.task == "download":
        for name in models if args.model == "all" else [args.model]:
            print(download_weights(name))
    elif args.task == "train":
        print(train(args.config, device=args.device, resume=args.resume))
    elif args.task == "evaluate":
        scores = evaluate(args.config, weights=args.weights, device=args.device, output=args.output)
        print(json.dumps(scores, indent=2))
    else:
        Predictor(args.weights, args.device, args.half).predict(args.input, args.output)
        print(args.output)
