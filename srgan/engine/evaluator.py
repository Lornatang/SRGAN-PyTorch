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
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from statistics import fmean

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from srgan.config import PRETRAINED_DIR, BenchmarkSource, Config, load_config
from srgan.data.dataset import BenchmarkDataset
from srgan.metrics.quality import EvaluationResult, compute_psnr_ssim, load_lpips_model
from srgan.utils.checkpoint import load_weights
from srgan.utils.image import save_image, tensor_to_bgr

from .runtime import resolve_device


def evaluate(
    config: Config | str | Path,
    weights: str | Path | None = None,
    device: str = "auto",
    output: str | Path | None = None,
    *,
    datasets: list[str] | None = None,
    lpips: bool = False,
) -> EvaluationResult:
    """Evaluate a standalone generator on stored benchmark pairs.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        weights (str | Path | None): Generator weights. Defaults to the
            local file named after the recipe in the pretrained model directory.
        device (str): CPU, CUDA device or automatic device selection.
        output (str | Path | None): Directory for reconstructed images,
            grouped by benchmark name.
        datasets (list[str] | None): Configured names, Hub IDs or local
            snapshots. Defaults to all benchmarks in the recipe.
        lpips (bool): Include the full-image RGB LPIPS distance.

    Returns:
        EvaluationResult: Image counts, quality scores and equally weighted benchmark means.

    Raises:
        FileNotFoundError: If the requested weights or local split cannot be found.
        ValueError: If the generator scale differs from the recipe or a benchmark
            fails validation.
    """
    recipe = load_config(config)
    if datasets is not None:
        sources = {src.name: src for src in recipe.evaluation.benchmarks}
        sources.update({src.dataset: src for src in recipe.evaluation.benchmarks})
        selected = tuple(sources.get(name) or BenchmarkSource(name) for name in datasets)
        recipe = replace(recipe, evaluation=replace(recipe.evaluation, benchmarks=selected))
    target = resolve_device(device)
    model = load_weights(Path(weights) if weights else Path(PRETRAINED_DIR, f"{recipe.name}.pt"))
    if model.architecture["scale"] != recipe.model.scale:
        raise ValueError("Generator and evaluation scale differ")
    if target.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    loaders = {src.name: DataLoader(BenchmarkDataset(src, recipe.model.scale), batch_size=1) for src in recipe.evaluation.benchmarks}
    return evaluate_batches(
        model.to(target),
        loaders,
        recipe,
        device=target,
        output=Path(output) if output else None,
        lpips_model=load_lpips_model(target) if lpips else None,
    )


@torch.inference_mode()
def evaluate_batches(
    model: nn.Module,
    loaders: Mapping[str, Iterable[dict]],
    config: Config,
    device: torch.device,
    output: Path | None = None,
    lpips_model: nn.Module | None = None,
    distributed: bool = False,
) -> EvaluationResult:
    """Measure image quality for a generator in evaluation mode.

    Each dataset contributes equally to the overall mean, regardless of its
    image count. Saving predictions does not change the metric inputs.

    Args:
        model (nn.Module): Generator on the evaluation device.
        loaders (Mapping[str, Iterable[dict]]): Named batches of LR inputs, GT targets and filenames.
        config (Config): Recipe specifying the border crop and luminance policy.
        device (torch.device): Device for the image batches and score accumulators.
        output (Path | None): Parent directory for per-dataset predictions.
        lpips_model (nn.Module | None): LPIPS model accepting full RGB images
            scaled to [-1, 1]. Omit to compute only PSNR and SSIM.
        distributed (bool): Sum each benchmark's scores and counts across disjoint rank partitions.

    Returns:
        EvaluationResult: Per-dataset counts and scores plus the mean of each metric.

    Raises:
        ValueError: If a loader is empty, a score is non-finite or a pair is invalid.
    """
    model.eval()
    metrics = ["psnr", "ssim"] + (["lpips"] if lpips_model is not None else [])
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
            scores = list(compute_psnr_ssim(sr, gt, config.model.scale, y_only=config.evaluation.y_only))
            if lpips_model is not None:
                # LPIPS needs the full RGB image, independent of the luminance metric protocol.
                scores.append(lpips_model(sr * 2 - 1, gt * 2 - 1).flatten())
            totals[:-1] += torch.stack(scores).sum(dim=1, dtype=torch.float64)
            count += len(sr)
            if output:
                for filename, image in zip(batch["name"], sr, strict=True):
                    save_image(Path(output, name, filename), tensor_to_bgr(image))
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
