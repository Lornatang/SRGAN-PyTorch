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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path
from typing import cast

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, DistributedSampler

from srgan.config import TRAIN_DIR, Config, load_config
from srgan.data import TrainingDataset, training_loaders
from srgan.data.transforms import downsample
from srgan.losses import ContentLoss
from srgan.metrics import load_lpips
from srgan.models import Discriminator, Generator
from srgan.utils.checkpoint import Progress, feature_identity, load_weights, restore_checkpoint, save_checkpoint, save_weights
from srgan.utils.runtime import training_device

from .evaluator import score
from .experiment import record_epoch, record_run


class _DiscriminatorLoss(nn.Module):
    """Run both discriminator passes inside one distributed forward call."""

    def __init__(self, discriminator: Discriminator):
        """Use the same discriminator for real and generated batches.

        Args:
            discriminator (Discriminator): Trainable classifier shared with the generator objective.
        """
        super().__init__()
        self.discriminator = discriminator

    def forward(self, gt: torch.Tensor, sr: torch.Tensor) -> torch.Tensor:
        """Compute the adversarial classification loss with separate BatchNorm statistics.

        Args:
            gt (torch.Tensor): Real RGB patches.
            sr (torch.Tensor): Detached reconstructions of the same shape.

        Returns:
            torch.Tensor: Sum of real and generated binary cross-entropy losses.
        """
        real = self.discriminator(gt)
        fake = self.discriminator(sr)
        return F.binary_cross_entropy_with_logits(real, torch.ones_like(real)) + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))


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
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.primary = self.world_size == 1 or dist.get_rank() == 0
        model, training = config.model, config.train
        self.cuda = device.type == "cuda"
        self.compiled = self.cuda and torch.cuda.get_device_capability(device)[0] >= 7 and find_spec("triton") is not None
        self.scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=self.cuda)
        self.stepped: set[Optimizer] = set()
        self.components: dict[str, nn.Module | Optimizer | MultiStepLR | torch.amp.GradScaler] = {"scaler": self.scaler}
        self.schedulers: list[MultiStepLR] = []
        self.generator = Generator(model.scale, model.channels, model.blocks)
        if model.initial_weights and not resume:
            self.generator.load_state_dict(load_weights(Path(model.initial_weights)).state_dict())
        self.g_optimizer, self.g_forward = self._register("generator", self.generator)
        self.ema = None
        if training.ema_decay is not None:
            self.ema = AveragedModel(self.generator, multi_avg_fn=get_ema_multi_avg_fn(training.ema_decay), use_buffers=training.ema_buffers)
            self.components["ema"] = self.ema
        self.discriminator = None
        self.d_optimizer: Adam | None = None
        self.d_forward: nn.Module | None = None
        if config.loss.adversarial:
            self.discriminator = Discriminator(model.channels)
            self.d_optimizer, self.d_forward = self._register("discriminator", self.discriminator)
        self.settings = {**config.resume_settings(), "dataset": metadata, "world_size": self.world_size, "device_type": device.type}
        self.content = None
        if config.loss.content:
            self.settings["features"] = feature_identity(features) if features is not None else "vgg19.IMAGENET1K_V1.conv5_4"
            self.content = ContentLoss(features).to(device)
            if self.cuda:
                self.content.features.to(memory_format=torch.channels_last)
            if self.compiled:
                self.content.compile()
        self.perceptual = load_lpips(device) if config.evaluation.selection_metric == "lpips" else None
        self.progress = restore_checkpoint(resume, self.components, self.settings) if resume else Progress()

    @property
    def exported(self) -> Generator:
        """The EMA generator when enabled, otherwise the live generator."""
        return self.generator if self.ema is None else cast(Generator, self.ema.module)

    def _register(self, name: str, model: Generator | Discriminator) -> tuple[Adam, nn.Module]:
        """Prepare a trainable network and register its checkpoint state.

        Args:
            name (str): Component name used for the model, optimizer and optional scheduler.
            model (Generator | Discriminator): Raw model shared by the optimizer and checkpoints.

        Returns:
            tuple[Adam, nn.Module]: Optimizer and the training-only forward module.
        """
        opt = self.config.optimizer
        model.to(self.device)
        if self.cuda:
            model.to(memory_format=torch.channels_last)
        # Validation, EMA and portable weights always use the unwrapped model.
        forward: nn.Module = _DiscriminatorLoss(cast(Discriminator, model)) if name == "discriminator" else model
        if self.compiled:
            forward = cast(nn.Module, torch.compile(forward))
        if self.world_size > 1:
            devices = [torch.cuda.current_device()] if self.cuda else None
            forward = DistributedDataParallel(forward, device_ids=devices, gradient_as_bucket_view=True)
        optimizer = Adam(model.parameters(), lr=opt.lr, eps=opt.eps, fused=self.cuda)
        self.components[name] = model
        self.components[f"{name}_optimizer"] = optimizer
        if opt.milestones:
            scheduler = MultiStepLR(optimizer, list(opt.milestones), gamma=opt.gamma)
            self.schedulers.append(scheduler)
            self.components[f"{name}_scheduler"] = scheduler
        return optimizer, forward

    def optimize(self, loss: torch.Tensor, optimizer: Adam) -> None:
        """Clear gradients, backpropagate one objective and request an optimizer step.

        Args:
            loss (torch.Tensor): Differentiable scalar objective for the selected network.
            optimizer (Adam): Optimizer whose parameters receive the gradients.
        """
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)

    def _finish_batch(self) -> None:
        """Advance the scaler and count only the Adam updates that took effect.

        Fused Adam can run its step hook even when AMP rejects a gradient.
        Read both optimizers' actual step counters together after the updates.
        """
        self.scaler.update()
        self.progress.step += 1
        steps: dict[Adam, torch.Tensor] = {}
        for optimizer in (self.g_optimizer, self.d_optimizer):
            if optimizer is not None and optimizer.state:
                first = optimizer.param_groups[0]["params"][0]
                steps[optimizer] = optimizer.state[first]["step"]
        if not steps:
            return
        counts = torch.stack(list(steps.values())).tolist()
        for active, count in zip(steps, counts, strict=True):
            if active is self.g_optimizer:
                if count <= self.progress.generator_updates:
                    continue
                self.progress.generator_updates = int(count)
                if self.ema is not None:
                    self.ema.update_parameters(self.generator)
            else:
                if count <= self.progress.discriminator_updates:
                    continue
                self.progress.discriminator_updates = int(count)
            self.stepped.add(active)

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
        if self.cuda:
            lr = lr.contiguous(memory_format=torch.channels_last)
            gt = gt.contiguous(memory_format=torch.channels_last)
        weights = self.config.loss
        discriminator = self.discriminator
        losses: dict[str, torch.Tensor] = {}
        with torch.autocast(self.device.type, enabled=self.cuda):
            sr = self.g_forward(lr)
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
            assert self.d_optimizer is not None and self.d_forward is not None
            discriminator.train().requires_grad_(True)
            with torch.autocast(self.device.type, enabled=self.cuda):
                losses["discriminator"] = self.d_forward(gt, sr.detach())
            self.optimize(losses["discriminator"], self.d_optimizer)

        self._finish_batch()
        return {name: value.detach() for name, value in losses.items()}

    def _save_epoch(self, run: Path, metrics: dict[str, float], executor: ThreadPoolExecutor | None = None) -> Future[None] | None:
        """Record common validation results and publish the epoch's artifacts.

        Args:
            run (Path): Experiment directory for portable weights and the full checkpoint.
            metrics (dict[str, float]): Mean PSNR, SSIM and optionally LPIPS on the holdout.
            executor (ThreadPoolExecutor | None, optional): Single background checkpoint writer.

        Returns:
            Future[None] | None: Write to await before saving another epoch, if asynchronous.
        """
        improved_lpips = metrics.get("lpips", float("inf")) < self.progress.best_lpips
        improved_psnr = self.progress.record(**metrics)
        improved = {"psnr": improved_psnr, "lpips": improved_lpips}
        if self.primary:
            paths = [Path(run, f"best_{name}.pt") for name, better in improved.items() if better]
            if improved[self.config.evaluation.selection_metric]:
                paths.append(Path(run, "best.pt"))
            if paths:
                save_weights(paths[0], self.exported, copies=tuple(paths[1:]))
        return save_checkpoint(Path(run, "last.pt"), self.progress, self.components, self.settings, executor=executor)

    def fit(self, training: DataLoader, validation: DataLoader, run: Path) -> None:
        """Train through the target epoch and export the final networks.

        Args:
            training (DataLoader): Shuffled uint8 RGB target patches.
            validation (DataLoader): Size-bucketed cached pairs from the local holdout shard.
            run (Path): Directory for logs, checkpoints and exported networks.

        Raises:
            RuntimeError: If an entire epoch completes without a generator update.
        """
        cfg = self.config.train
        with ExitStack() as stack:
            if self.cuda:
                stack.callback(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
            writer = None
            executor = None
            if self.primary:
                from torch.utils.tensorboard import SummaryWriter

                writer = stack.enter_context(SummaryWriter(str(Path(run, "tensorboard"))))
                executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="srgan-save"))
            pending = None
            while self.progress.epoch < cfg.epochs:
                epoch = self.progress.epoch
                cast(DistributedSampler, training.sampler).set_epoch(epoch)
                cast(TrainingDataset, training.dataset).epoch.fill_(epoch)
                self.stepped.clear()
                self.generator.train()
                if self.cuda:
                    torch.backends.cudnn.benchmark = True
                for index, batch in enumerate(training):
                    gt = batch["gt"].to(self.device, non_blocking=True).float().div_(255)
                    lr = downsample(gt, self.config.model.scale)
                    losses = self.train_step(lr, gt)
                    if index % cfg.log_interval == 0:
                        values = torch.stack(list(losses.values()))
                        if self.world_size > 1:
                            dist.all_reduce(values)
                            values.div_(self.world_size)
                        if writer is not None:
                            scalars = dict(zip(losses, values.tolist(), strict=True))
                            for name, value in scalars.items():
                                writer.add_scalar(f"train/{name}", value, self.progress.step)
                            print(f"Epoch {epoch + 1} batch {index + 1}/{len(training)} loss {scalars['generator']:.6f}")
                if self.g_optimizer not in self.stepped:
                    raise RuntimeError("No generator updates completed in this epoch")
                for scheduler in self.schedulers:
                    if scheduler.optimizer in self.stepped:
                        scheduler.step()

                # The holdout contains varying shapes. Avoid tuning each one separately.
                if self.cuda:
                    torch.backends.cudnn.benchmark = False
                # Local BatchNorm updates can differ. All shards must score the same exported network.
                if self.world_size > 1:
                    for network in (self.generator, self.discriminator, self.ema):
                        if network is None:
                            continue
                        for buffer in network.buffers():
                            if buffer.device.type == self.device.type:
                                dist.broadcast(buffer, src=0)
                metrics = score(
                    self.exported, {"holdout": validation}, self.config, self.device, perceptual=self.perceptual, distributed=self.world_size > 1
                )
                if pending is not None:
                    pending.result()
                pending = self._save_epoch(run, metrics["mean"], executor)
                if writer is not None:
                    record_epoch(run, self.progress, metrics, writer.add_scalar)
            if pending is not None:
                pending.result()
        if self.primary:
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
    with training_device(device) as target:
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if world_size > 1 else 0
        random.seed(cfg.train.seed + rank)
        torch.manual_seed(cfg.train.seed + rank)
        training, validation, metadata = training_loaders(cfg, target, rank=rank, world_size=world_size)
        checkpoint = Path(resume) if resume else None
        trainer = Trainer(cfg, target, checkpoint, features, metadata=metadata)
        if trainer.progress.epoch >= cfg.train.epochs:
            raise ValueError("Set train.epochs higher than the completed epoch to resume")
        run = checkpoint.parent if checkpoint else Path(output, cfg.name, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if world_size > 1:
            paths = [str(run)]
            dist.broadcast_object_list(paths, src=0)
            run = Path(paths[0])
        if rank == 0:
            run.mkdir(parents=True, exist_ok=bool(checkpoint))
            record_run(run, cfg, target, metadata, "inductor" if trainer.compiled else "eager")
        trainer.fit(training, validation, run)
        if world_size > 1:
            dist.barrier()
        return run
