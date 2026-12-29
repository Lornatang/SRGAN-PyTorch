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
import random
from datetime import datetime
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from srgan.config import TRAIN_DIR, Config, load_config
from srgan.data import training_loaders
from srgan.losses import ContentLoss
from srgan.metrics import load_lpips
from srgan.models import Discriminator, Generator
from srgan.utils.checkpoint import Progress, feature_identity, load_weights, restore_checkpoint, save_checkpoint, save_weights
from srgan.utils.runtime import resolve_device

from .evaluator import score
from .experiment import record_epoch, record_run


class Trainer:
    """Manage optimization, validation and checkpoints for one experiment.

    Attributes:
        config (Config): Validated recipe for this run.
        device (torch.device): Device holding the networks and input batches.
        generator (Generator): Live network updated by the generator optimizer.
        discriminator (Discriminator | None): Classifier used by the adversarial loss.
        content (ContentLoss | None): Frozen extractor and feature loss, when enabled.
        ema (AveragedModel | None): Smoothed generator used for validation and export.
        progress (Progress): Batch counts, accepted updates and validation history.
    """

    def __init__(
        self, config: Config, device: torch.device, resume: Path | None = None, features: nn.Module | None = None, *, metadata: dict | None = None
    ):
        """Initialize the networks required by the active objectives.

        Args:
            config (Config): Model, optimization, loss and evaluation settings.
            device (torch.device): Device for model parameters and training batches.
            resume (Path | None, optional): Full checkpoint to restore in place of initial weights.
            features (nn.Module | None, optional): Custom extractor for the content loss.
                The default uses VGG19 through conv5_4 before the activation.
            metadata (dict | None, optional): Dataset identity and holdout information
                saved with the checkpoint and compared on resume.

        Raises:
            ValueError: If the supplied checkpoint does not match the current experiment.
        """
        self.config = config
        self.device = device
        model, training = config.model, config.train
        self.amp = training.amp and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=self.amp)
        self.stepped: set[Optimizer] = set()
        self.components: dict[str, nn.Module | Optimizer | MultiStepLR | torch.amp.GradScaler] = {"scaler": self.scaler}
        self.schedulers: list[MultiStepLR] = []
        self.generator = Generator(model.scale, model.channels, model.blocks)
        if model.initial_weights and not resume:
            self.generator.load_state_dict(load_weights(Path(model.initial_weights)).state_dict())
        self.g_optimizer = self._register("generator", self.generator)
        self.ema = None
        if training.ema_decay is not None:
            self.ema = AveragedModel(self.generator, multi_avg_fn=get_ema_multi_avg_fn(training.ema_decay), use_buffers=training.ema_buffers)
            self.components["ema"] = self.ema
        self.discriminator = None
        self.d_optimizer = None
        if config.loss.adversarial:
            self.discriminator = Discriminator(model.channels)
            self.d_optimizer = self._register("discriminator", self.discriminator)
        self.settings = {**config.resume_settings(), "dataset": metadata}
        self.content = None
        if config.loss.content:
            self.settings["features"] = feature_identity(features) if features is not None else "vgg19.IMAGENET1K_V1.conv5_4"
            self.content = ContentLoss(features).to(device)
            if device.type == "cuda":
                self.content.features.to(memory_format=torch.channels_last)
        self.perceptual = load_lpips(device) if config.evaluation.selection_metric == "lpips" else None
        self.progress = restore_checkpoint(resume, self.components, self.settings) if resume else Progress()

    @property
    def exported(self) -> Generator:
        """The EMA generator when enabled, otherwise the live generator."""
        return self.generator if self.ema is None else cast(Generator, self.ema.module)

    def _register(self, name: str, model: nn.Module) -> Adam:
        """Prepare a trainable network and register its checkpoint state.

        Args:
            name (str): Component name used for the model, optimizer and optional scheduler.
            model (nn.Module): Network to move to the training device and optionally compile.

        Returns:
            Adam: Optimizer with a hook that records accepted parameter updates.
        """
        opt = self.config.optimizer
        model.to(self.device)
        if self.device.type == "cuda":
            model.to(memory_format=torch.channels_last)
        if self.config.train.compile:
            model.compile()
        optimizer = Adam(model.parameters(), lr=opt.lr, eps=opt.eps)
        optimizer.register_step_post_hook(self._after_step)
        self.components[name] = model
        self.components[f"{name}_optimizer"] = optimizer
        if opt.milestones:
            scheduler = MultiStepLR(optimizer, list(opt.milestones), gamma=opt.gamma)
            self.schedulers.append(scheduler)
            self.components[f"{name}_scheduler"] = scheduler
        return optimizer

    def _after_step(self, optimizer: Optimizer, args: tuple, kwargs: dict) -> None:
        """Record an accepted optimizer step and update the generator average.

        The gradient scaler may skip either network independently. This hook runs
        only when the optimizer actually takes a step.

        Args:
            optimizer (Optimizer): Optimizer that completed the step.
            args (tuple): Positional arguments forwarded by the PyTorch step hook.
            kwargs (dict): Keyword arguments forwarded by the PyTorch step hook.
        """
        self.stepped.add(optimizer)
        if optimizer is self.g_optimizer:
            self.progress.generator_updates += 1
            if self.ema is not None:
                self.ema.update_parameters(self.generator)
        else:
            self.progress.discriminator_updates += 1

    def optimize(self, loss: torch.Tensor, optimizer: Adam) -> None:
        """Clear gradients, backpropagate one objective and request an optimizer step.

        Args:
            loss (torch.Tensor): Differentiable scalar objective for the selected network.
            optimizer (Adam): Optimizer whose parameters receive the gradients.
        """
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)

    def train_step(self, lr: torch.Tensor, gt: torch.Tensor) -> dict[str, torch.Tensor]:
        """Optimize the active losses and update the gradient scaler once per batch.

        SRResNet uses only pixel loss. Both stages compute it on unclipped RGB
        predictions so out-of-range pixels still receive gradients. The content
        network and discriminator consume clipped images.

        Args:
            lr (torch.Tensor): Low-resolution RGB inputs in NCHW layout on the training device.
            gt (torch.Tensor): Aligned high-resolution RGB targets in the same layout.

        Returns:
            dict[str, torch.Tensor]: Detached scalar losses for the active objectives and networks.
        """
        if self.device.type == "cuda":
            lr = lr.contiguous(memory_format=torch.channels_last)
            gt = gt.contiguous(memory_format=torch.channels_last)
        weights = self.config.loss
        discriminator = self.discriminator
        losses: dict[str, torch.Tensor] = {}
        with torch.autocast(self.device.type, enabled=self.amp):
            sr = self.generator(lr)
            if weights.pixel:
                losses["pixel"] = weights.pixel * F.mse_loss(sr, gt)
            if self.content is not None or discriminator is not None:
                sr = sr.clamp(0, 1)
                if self.content is not None:
                    losses["content"] = weights.content * self.content(sr, gt)
                if discriminator is not None:
                    # Freeze both parameters and BatchNorm statistics for the generator update.
                    discriminator.eval().requires_grad_(False)
                    logits = discriminator(sr)
                    losses["adversarial"] = weights.adversarial * F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
                losses["generator"] = torch.stack(list(losses.values())).sum()
            else:
                losses["generator"] = losses["pixel"]
        self.optimize(losses["generator"], self.g_optimizer)

        if discriminator is not None:
            assert self.d_optimizer is not None
            discriminator.train().requires_grad_(True)
            with torch.autocast(self.device.type, enabled=self.amp):
                real = discriminator(gt)
                fake = discriminator(sr.detach())
                real_loss = F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                fake_loss = F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
                losses["discriminator"] = real_loss + fake_loss
            self.optimize(losses["discriminator"], self.d_optimizer)

        self.scaler.update()
        self.progress.step += 1
        return {name: value.detach() for name, value in losses.items()}

    def _save_epoch(self, run: Path, metrics: dict[str, float]) -> None:
        """Record validation scores and persist the best and latest states.

        Args:
            run (Path): Experiment directory for portable weights and the full checkpoint.
            metrics (dict[str, float]): Mean PSNR, SSIM and optionally LPIPS on the holdout.
        """
        improved_lpips = metrics.get("lpips", float("inf")) < self.progress.best_lpips
        improved_psnr = self.progress.record(**metrics)
        improved = {"psnr": improved_psnr, "lpips": improved_lpips}
        for name, better in improved.items():
            if better:
                save_weights(Path(run, f"best_{name}.pt"), self.exported)
        if improved[self.config.evaluation.selection_metric]:
            save_weights(Path(run, "best.pt"), self.exported)
        save_checkpoint(Path(run, "last.pt"), self.progress, self.components, self.settings)

    def fit(self, training: DataLoader, validation: DataLoader, run: Path) -> None:
        """Train through the target epoch and export the final networks.

        Args:
            training (DataLoader): Shuffled batches of low-resolution inputs and targets.
            validation (DataLoader): Fixed crops from held-out originals.
            run (Path): Directory for logs, checkpoints and exported networks.

        Raises:
            RuntimeError: If an entire epoch completes without a generator update.
        """
        from torch.utils.tensorboard import SummaryWriter

        with SummaryWriter(str(Path(run, "tensorboard"))) as writer:
            while self.progress.epoch < self.config.train.epochs:
                self.stepped.clear()
                self.generator.train()
                for index, batch in enumerate(training):
                    losses = self.train_step(batch["lr"].to(self.device, non_blocking=True), batch["gt"].to(self.device, non_blocking=True))
                    if index % self.config.train.log_interval == 0:
                        for name, value in losses.items():
                            writer.add_scalar(f"train/{name}", value.item(), self.progress.step)
                        print(f"Epoch {self.progress.epoch + 1} batch {index + 1}/{len(training)} loss {losses['generator'].item():.6f}")
                if self.g_optimizer not in self.stepped:
                    raise RuntimeError("No generator updates completed in this epoch")
                for scheduler in self.schedulers:
                    if scheduler.optimizer in self.stepped:
                        scheduler.step()
                metrics = score(self.exported, {"holdout": validation}, self.config, self.device, perceptual=self.perceptual)
                self._save_epoch(run, metrics["mean"])
                record_epoch(run, self.progress, metrics, writer.add_scalar)
        save_weights(Path(run, "generator.pt"), self.exported)
        if self.discriminator is not None:
            save_weights(Path(run, "discriminator.pt"), self.discriminator)


def train(
    config: Config | str | Path,
    *,
    device: str = "auto",
    output: str | Path = TRAIN_DIR,
    resume: str | Path | None = None,
    features: nn.Module | None = None,
) -> Path:
    """Start a new experiment or resume from an epoch boundary.

    Validation uses the fixed holdout from the training source. The reporting
    benchmarks are loaded separately by the evaluation command.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        device (str, optional): CPU, CUDA device or automatic device selection.
        output (str | Path, optional): Parent directory for new experiments.
        resume (str | Path | None, optional): Full training checkpoint. A resumed run
            continues in the checkpoint directory and ignores the output argument.
        features (nn.Module | None, optional): Frozen feature extractor to use in
            place of the default VGG19 content network.

    Returns:
        Path: Run directory containing the metrics, checkpoints and exported weights.

    Raises:
        ValueError: If the recipe or snapshot is invalid, the checkpoint is
            incompatible or the target epoch has already been reached.
        RuntimeError: If an epoch finishes without a generator update.
    """
    cfg = load_config(config)
    target = resolve_device(device)
    random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    training, validation, metadata = training_loaders(cfg, target)
    checkpoint = Path(resume) if resume else None
    trainer = Trainer(cfg, target, checkpoint, features, metadata=metadata)
    if trainer.progress.epoch >= cfg.train.epochs:
        raise ValueError("Set train.epochs higher than the completed epoch to resume")
    run = checkpoint.parent if checkpoint else Path(output, cfg.name, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(parents=True, exist_ok=bool(checkpoint))
    record_run(run, cfg, target, metadata)
    trainer.fit(training, validation, run)
    return run
