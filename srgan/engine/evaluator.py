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
from dataclasses import replace
from pathlib import Path
from statistics import fmean
from typing import TypedDict

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from srgan.config import PRETRAINED_DIR, Config, Source, load_config
from srgan.data import PairedDataset
from srgan.metrics import image_quality, load_lpips
from srgan.utils.checkpoint import load_weights
from srgan.utils.image import to_bgr, write_image
from srgan.utils.runtime import resolve_device


class Evaluation(TypedDict):
    """Report image counts and quality metrics for one generator.

    Attributes:
        datasets (dict[str, dict[str, float]]): Sample count and per-image score
            averages keyed by dataset name.
        mean (dict[str, float]): Equally weighted dataset means for each quality metric.
    """

    datasets: dict[str, dict[str, float]]
    mean: dict[str, float]


@torch.inference_mode()
def score(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    config: Config,
    device: torch.device,
    output: Path | None = None,
    perceptual: nn.Module | None = None,
    distributed: bool = False,
) -> Evaluation:
    """Measure image quality for a generator in evaluation mode.

    Each dataset contributes equally to the overall mean, regardless of its
    image count. Saving predictions does not change the metric inputs.

    Args:
        model (nn.Module): Generator on the evaluation device.
        loaders (dict[str, DataLoader]): Named loaders yielding LR, GT and filename batches.
        config (Config): Recipe specifying the border crop and luminance policy.
        device (torch.device): Device for the image batches and score accumulators.
        output (Path | None, optional): Parent directory for per-dataset predictions.
        perceptual (nn.Module | None, optional): LPIPS model accepting full RGB images
            scaled to [-1, 1]. Omit to compute only PSNR and SSIM.
        distributed (bool, optional): Sum holdout scores and counts across disjoint rank partitions.

    Returns:
        Evaluation: Per-dataset counts and scores plus the mean of each metric.

    Raises:
        ValueError: If a loader is empty, a score is non-finite or a pair is invalid.
    """
    model.eval()
    metrics = ["psnr", "ssim"] + (["lpips"] if perceptual is not None else [])
    datasets = {}
    for name, loader in loaders.items():
        totals = torch.zeros(len(metrics) + 1, device=device, dtype=torch.float64)
        count = 0
        for batch in loader:
            lr = batch["lr"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            if device.type == "cuda":
                lr = lr.contiguous(memory_format=torch.channels_last)
            sr = model(lr).clamp(0, 1)
            scores = list(image_quality(sr, gt, config.model.scale, config.evaluation.y_only))
            if perceptual is not None:
                # LPIPS needs the full RGB image, independent of the luminance metric protocol.
                scores.append(perceptual(sr * 2 - 1, gt * 2 - 1).flatten())
            totals[:-1] += torch.stack(scores).sum(dim=1, dtype=torch.float64)
            count += len(sr)
            if output:
                for filename, image in zip(batch["name"], sr, strict=True):
                    write_image(Path(output, name, filename), to_bgr(image))
        totals[-1] = count
        if distributed:
            dist.all_reduce(totals)
        totals = totals.cpu()
        count = int(totals[-1].item())
        if not count or not torch.isfinite(totals).all():
            raise ValueError(f"Empty or non-finite scores for {name}")
        datasets[name] = dict(zip(metrics, (totals[:-1] / count).tolist(), strict=True), num_images=count)
    mean = {key: fmean(scores[key] for scores in datasets.values()) for key in metrics}
    return {"datasets": datasets, "mean": mean}


def evaluate(
    config: Config | str | Path,
    weights: str | Path | None = None,
    device: str = "auto",
    output: str | Path | None = None,
    *,
    datasets: list[str] | None = None,
    lpips: bool = False,
) -> Evaluation:
    """Evaluate a standalone generator on stored benchmark pairs.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        weights (str | Path | None, optional): Generator weights. Defaults to the
            local file named after the recipe in the pretrained model directory.
        device (str, optional): CPU, CUDA device or automatic device selection.
        output (str | Path | None, optional): Directory for reconstructed images,
            grouped by benchmark name.
        datasets (list[str] | None, optional): Configured names, Hub IDs or local
            snapshots. Defaults to all benchmarks in the recipe.
        lpips (bool, optional): Include the full-image RGB LPIPS distance.

    Returns:
        Evaluation: Image counts, quality scores and equally weighted benchmark means.

    Raises:
        FileNotFoundError: If the requested weights or local split cannot be found.
        ValueError: If the generator scale differs from the recipe or a benchmark
            fails validation.
    """
    cfg = load_config(config)
    if datasets is not None:
        sources = {src.name: src for src in cfg.evaluation.benchmarks}
        sources.update({src.dataset: src for src in cfg.evaluation.benchmarks})
        selected = tuple(sources.get(name) or Source(name) for name in datasets)
        cfg = replace(cfg, evaluation=replace(cfg.evaluation, benchmarks=selected))
    target = resolve_device(device)
    model = load_weights(Path(weights) if weights else Path(PRETRAINED_DIR, f"{cfg.name}.pt"))
    if model.architecture["scale"] != cfg.model.scale:
        raise ValueError("Generator and evaluation scale differ")
    if target.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    loaders = {src.name: DataLoader(PairedDataset(src, cfg.model.scale), batch_size=1) for src in cfg.evaluation.benchmarks}
    return score(model.to(target), loaders, cfg, target, Path(output) if output else None, load_lpips(target) if lpips else None)
