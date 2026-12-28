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
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from srgan.config import TRAIN_DIR, Config, load_config
from srgan.data import TrainingDataset
from srgan.losses import ContentLoss
from srgan.models import Discriminator, Generator
from srgan.utils.checkpoint import Progress, load_weights, restore_checkpoint, save_checkpoint, save_weights
from srgan.utils.runtime import resolve_device

from .evaluator import score, validation_loaders
from .experiment import record_epoch, record_run


def _init_worker(worker_id: int) -> None:
    """Limit worker thread pools to avoid CPU oversubscription.

    Args:
        worker_id (int): DataLoader worker index.
    """
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def training_loader(config: Config, device: torch.device) -> DataLoader:
    """Build shuffled full batches of training patches.

    Args:
        config (Config): Training data and worker settings.
        device (torch.device): Destination for the batches.

    Returns:
        DataLoader: A shuffled training loader.
    """
    dataset = TrainingDataset(Path(config.train_dir), config.scale, config.patch_size)
    if len(dataset) < config.batch_size:
        raise ValueError("Training images must fill at least one batch")
    options: dict[str, Any] = {}
    if config.workers:
        options = {"prefetch_factor": 2, "worker_init_fn": _init_worker}
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        **options,
    )


class Trainer:
    """Own the networks and optimizer states of one experiment."""

    def __init__(self, config: Config, device: torch.device, resume: Path | None, features: nn.Module | None):
        """Initialize the selected training stage.

        Args:
            config (Config): Validated recipe.
            device (torch.device): Target for model parameters and batches.
            resume (Path | None): Full checkpoint to restore instead of initializing weights.
            features (nn.Module | None): Optional frozen perceptual extractor for adversarial training.
        """
        self.config = config
        self.device = device
        self.amp = config.amp and device.type == "cuda"
        # VGG feature losses can overflow float16 before the scaler adapts.
        self.scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=self.amp)
        self.stepped: set[Optimizer] = set()
        self.components: dict[str, Any] = {"scaler": self.scaler}
        self.schedulers: list[MultiStepLR] = []
        self.generator = Generator(config.scale, config.channels, config.blocks)
        if config.initial_weights and not resume:
            pretrained = load_weights(Path(config.initial_weights))
            self.generator.load_state_dict(pretrained.state_dict())
        self.g_optimizer = self._register("generator", self.generator)
        self.ema = None
        if config.ema_decay is not None:
            self.ema = AveragedModel(self.generator, multi_avg_fn=get_ema_multi_avg_fn(config.ema_decay))
            self.components["ema"] = self.ema
        if config.stage == "srgan":
            self.discriminator = Discriminator(config.channels)
            self.d_optimizer = self._register("discriminator", self.discriminator)
            self.content = ContentLoss(features).to(device)
            if device.type == "cuda":
                self.content.features.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
        self.progress = restore_checkpoint(resume, self.components, config.resume_settings()) if resume else Progress()

    def _export_generator(self) -> Generator:
        """Return the generator used for validation and export.

        Returns:
            Generator: EMA generator when configured, otherwise the live generator.
        """
        if self.ema is None:
            return self.generator
        return cast(Generator, self.ema.module)

    def _register(self, name: str, model: nn.Module) -> Adam:
        """Prepare a network and include its state in the shared checkpoint.

        Args:
            name (str): Unique network role.
            model (nn.Module): Trainable network.

        Returns:
            Adam: Configured optimizer for the network.
        """
        cfg = self.config
        model.to(self.device)
        if self.device.type == "cuda":
            model.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
        if cfg.compile:
            model.compile()
        optimizer = Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_eps)
        optimizer.register_step_post_hook(self._after_step)
        self.components[name] = model
        self.components[f"{name}_optimizer"] = optimizer
        if cfg.lr_milestones:
            scheduler = MultiStepLR(optimizer, list(cfg.lr_milestones), gamma=cfg.lr_gamma)
            self.schedulers.append(scheduler)
            self.components[f"{name}_scheduler"] = scheduler
        return optimizer

    def _after_step(self, optimizer: Optimizer, args: tuple, kwargs: dict) -> None:
        """Advance EMA and mark schedulers only after a successful parameter update.

        Args:
            optimizer (Optimizer): Optimizer whose step was accepted by the gradient scaler.
            args (tuple): Positional arguments supplied by the PyTorch hook.
            kwargs (dict): Keyword arguments supplied by the PyTorch hook.
        """
        self.stepped.add(optimizer)
        if optimizer is self.g_optimizer and self.ema is not None:
            self.ema.update_parameters(self.generator)

    def _optimize(self, loss: Tensor, optimizer: Adam) -> None:
        """Backpropagate one objective and step its optimizer.

        Args:
            loss (Tensor): Differentiable scalar.
            optimizer (Adam): Owner of the trainable parameters.
        """
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)

    def train_step(self, lr: Tensor, gt: Tensor) -> dict[str, Tensor]:
        """Apply reconstruction and, when enabled, alternating GAN updates.

        Args:
            lr (Tensor): Low-resolution inputs on the selected device.
            gt (Tensor): Paired training targets.

        Returns:
            dict[str, Tensor]: Detached per-batch loss values.
        """
        cfg = self.config
        gan = cfg.stage == "srgan"
        if self.device.type == "cuda":
            lr = lr.contiguous(memory_format=torch.channels_last)
            gt = gt.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, enabled=self.amp):
            sr = self.generator(lr)
            losses: dict[str, Tensor] = {}
            total = torch.zeros((), device=sr.device)
            if cfg.pixel_weight:
                losses["pixel"] = cfg.pixel_weight * F.mse_loss(sr, gt)
                total = total + losses["pixel"]
            if gan:
                if cfg.content_weight:
                    losses["content"] = cfg.content_weight * self.content(sr, gt)
                    total = total + losses["content"]
                if cfg.adversarial_weight:
                    self.discriminator.eval().requires_grad_(False)
                    prediction = self.discriminator(sr)
                    losses["adversarial"] = cfg.adversarial_weight * F.binary_cross_entropy_with_logits(
                        prediction, torch.ones_like(prediction)
                    )
                    total = total + losses["adversarial"]
        if total.requires_grad:
            self._optimize(total, self.g_optimizer)
        losses["generator"] = total
        if gan and cfg.adversarial_weight:
            self.discriminator.train().requires_grad_(True)
            with torch.autocast(self.device.type, enabled=self.amp):
                real = self.discriminator(gt)
                fake = self.discriminator(sr.detach())
                real_loss = F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                fake_loss = F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
                losses["discriminator"] = real_loss + fake_loss
            self._optimize(losses["discriminator"], self.d_optimizer)
        self.scaler.update()
        self.progress.step += 1
        return {name: value.detach() for name, value in losses.items()}

    def fit(self, training: DataLoader, validation: dict[str, DataLoader], run: Path) -> None:
        """Train, validate and persist every completed epoch.

        Args:
            training (DataLoader): Shuffled training batches.
            validation (dict[str, DataLoader]): Paired images grouped by dataset name.
            run (Path): Experiment directory.
        """
        from torch.utils.tensorboard import SummaryWriter

        with SummaryWriter(str(Path(run, "tensorboard"))) as writer:
            while self.progress.epoch < self.config.epochs:
                self.stepped.clear()
                self.generator.train()
                for index, batch in enumerate(training):
                    losses = self.train_step(batch["lr"].to(self.device, non_blocking=True), batch["gt"].to(self.device, non_blocking=True))
                    if index % self.config.log_interval == 0:
                        for name, value in losses.items():
                            writer.add_scalar(f"train/{name}", value.item(), self.progress.step)
                        print(f"Epoch {self.progress.epoch + 1} batch {index + 1}/{len(training)} loss {losses['generator'].item():.6f}")
                for scheduler in self.schedulers:
                    if scheduler.optimizer in self.stepped:
                        scheduler.step()
                exported = self._export_generator()
                metrics = score(exported, validation, self.config, self.device)
                improved = self.progress.record(**metrics["mean"])
                if improved:
                    save_weights(Path(run, "best.pt"), exported)
                save_checkpoint(Path(run, "last.pt"), self.progress, self.components, self.config.resume_settings())
                record_epoch(run, self.progress, metrics, writer)
        exported = self._export_generator()
        save_weights(Path(run, "generator.pt"), exported)
        if self.config.stage == "srgan":
            save_weights(Path(run, "discriminator.pt"), self.discriminator)


def train(
    config: Config | str | Path,
    *,
    device: str = "auto",
    output: str | Path = TRAIN_DIR,
    resume: str | Path | None = None,
    features: nn.Module | None = None,
) -> Path:
    """Start or resume an experiment.

    Args:
        config (Config | str | Path): Recipe object or YAML path.
        device (str, optional): Auto, CPU or a CUDA device. Defaults to ``'auto'``.
        output (str | Path, optional): Root for newly created run directories. Defaults to ``TRAIN_DIR``.
        resume (str | Path | None, optional): Full checkpoint to continue in its existing run directory. Defaults to ``None``.
        features (nn.Module | None, optional): Optional perceptual extractor in place of VGG19. Defaults to ``None``.

    Returns:
        Path: Directory containing the trained weights and full checkpoint.
    """
    cfg = load_config(config)
    target = resolve_device(device)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if target.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.manual_seed_all(cfg.seed)
    training = training_loader(cfg, target)
    validation = validation_loaders(cfg)
    checkpoint = Path(resume) if resume else None
    trainer = Trainer(cfg, target, checkpoint, features)
    run = checkpoint.parent if checkpoint else Path(output, cfg.name, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    run.mkdir(parents=True, exist_ok=bool(checkpoint))
    record_run(run, cfg, target)
    trainer.fit(training, validation, run)
    return run
