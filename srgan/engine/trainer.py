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
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from functools import partial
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

from srgan.config import TRAIN_DIR, Config, ModelConfig, load_config
from srgan.data.dataset import TrainingDataset, build_training_data
from srgan.losses.content_loss import ContentLoss
from srgan.metrics.quality import EvaluationResult, load_lpips_model
from srgan.models.networks import Discriminator, Generator
from srgan.utils.checkpoint import TrainingProgress, TrainingRecords, load_checkpoint, load_weights, save_checkpoint, save_weights
from srgan.utils.image import bicubic_downsample

from .evaluator import evaluate_batches
from .runtime import TrainingContext, build_epoch_record, log_epoch_metrics, save_run_metadata, training_context


class Trainer:
    """Manage optimization, validation and checkpoints for one experiment.

    Attributes:
        config (Config): Validated recipe for this run.
        device (torch.device): Device holding the networks and input batches.
        generator (Generator): Live network updated by the generator optimizer.
        eval_generator (Generator): Averaged or live generator used for validation and export.
        discriminator (Discriminator | None): Classifier used by the adversarial loss.
        content_loss (ContentLoss | None): Frozen extractor and feature loss, when enabled.
        ema (AveragedModel | None): Smoothed generator used for validation and export.
        progress (TrainingProgress): Batch counts, accepted updates and validation history.
    """

    def __init__(
        self,
        config: Config,
        context: TrainingContext,
        resume: Path | None = None,
        features: nn.Module | None = None,
        *,
        metadata: dict | None = None,
    ) -> None:
        """Initialize the networks required by the active objectives.

        Args:
            config (Config): Model, optimization, loss and evaluation settings.
            context (TrainingContext): Device and distributed process identity.
            resume (Path | None): Full checkpoint to restore in place of initial weights.
            features (nn.Module | None): Custom extractor for the content loss.
                The default uses VGG19 through relu5_4.
            metadata (dict | None): Training and benchmark snapshot identities
                saved with the checkpoint and compared on resume.

        Raises:
            ValueError: If the supplied checkpoint does not match the current experiment.
        """
        self.config = config
        self.context = context
        self.device = context.device
        model, training = config.model, config.train
        self.use_cuda = self.device.type == "cuda"
        self.use_compile = self.use_cuda and torch.cuda.get_device_capability(self.device)[0] >= 7 and find_spec("triton") is not None
        self.scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=self.use_cuda)
        self.updated_optimizers: set[Optimizer] = set()
        self.components: dict[str, nn.Module | Optimizer | MultiStepLR | torch.amp.GradScaler] = {"scaler": self.scaler}
        self.schedulers: list[MultiStepLR] = []
        self.generator = _build_generator(model, resume)
        self.generator_optimizer, self.generator_forward = self._prepare_model("generator", self.generator)
        self.ema = None
        if training.ema_decay is not None:
            self.ema = AveragedModel(self.generator, multi_avg_fn=get_ema_multi_avg_fn(training.ema_decay), use_buffers=training.ema_buffers)
            self.components["ema"] = self.ema
        self.eval_generator = self.generator if self.ema is None else cast(Generator, self.ema.module)
        self.discriminator = None
        self.discriminator_optimizer: Adam | None = None
        self.discriminator_forward: nn.Module | None = None
        self.settings = {
            **config.build_resume_settings(),
            "dataset": metadata,
            "world_size": self.context.world_size,
            "device_type": self.device.type,
        }
        self.content_loss = None
        if model.stage == "srgan":
            self.discriminator = Discriminator(model.channels)
            self.discriminator_optimizer, self.discriminator_forward = self._prepare_model("discriminator", self.discriminator)
            self.content_loss = ContentLoss(features).to(self.device)
            self.settings["features"] = self.content_loss.identity
            if self.use_cuda:
                self.content_loss.features.to(memory_format=torch.channels_last)
            if self.use_compile:
                self.content_loss.compile()
        self.lpips_model = load_lpips_model(self.device) if config.evaluation.selection_metric == "lpips" else None
        if resume:
            self.progress, self.records = load_checkpoint(resume, self.components, self.settings, rank=context.rank)
        else:
            self.progress, self.records = TrainingProgress(), TrainingRecords()

    def train_batch(self, lr: torch.Tensor, gt: torch.Tensor) -> dict[str, torch.Tensor]:
        """Optimize the active losses and update the gradient scaler once per batch.

        SRResNet uses MSE on raw predictions. SRGAN feeds clipped predictions
        to VGG19 and the discriminator and has no pixel reconstruction term.

        Args:
            lr (torch.Tensor): Low-resolution RGB inputs in NCHW layout on the training device.
            gt (torch.Tensor): Aligned high-resolution RGB targets in the same layout.

        Returns:
            dict[str, torch.Tensor]: Detached scalar losses for the active objectives and networks.
        """
        if self.use_cuda:
            lr = lr.contiguous(memory_format=torch.channels_last)
            gt = gt.contiguous(memory_format=torch.channels_last)
        sr, losses = self._train_generator(lr, gt)
        if self.discriminator is not None:
            losses["discriminator"] = self._train_discriminator(gt, sr.detach())
        self._update_training_state()
        return {name: value.detach() for name, value in losses.items()}

    def train_epoch(self, training: DataLoader, log: Callable[[str, float, int], None] | None) -> None:
        """Train one shuffled epoch and advance schedulers with accepted updates.

        Args:
            training (DataLoader): Rank-local batches of high-resolution patches.
            log (Callable[[str, float, int], None] | None): Scalar logger on the primary rank.

        Raises:
            RuntimeError: If the generator did not complete an update.
        """
        training_config = self.config.train
        epoch = self.progress.epoch
        cast(DistributedSampler, training.sampler).set_epoch(epoch)
        cast(TrainingDataset, training.dataset).epoch.fill_(epoch)
        self.updated_optimizers.clear()
        self.generator.train()
        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
        for index, batch in enumerate(training):
            gt = batch["gt"].to(self.device, non_blocking=True).float().div_(255)
            lr = bicubic_downsample(gt, self.config.model.scale)
            losses = self.train_batch(lr, gt)
            if self.progress.step == 1 or self.progress.step % training_config.log_interval == 0:
                values = torch.stack(list(losses.values()))
                if self.context.distributed:
                    dist.all_reduce(values)
                    values.div_(self.context.world_size)
                if log is not None:
                    scalars = dict(zip(losses, values.tolist(), strict=True))
                    for name, value in scalars.items():
                        log(f"train/{name}", value, self.progress.step)
                    print(f"Epoch {epoch + 1}/{training_config.epochs} batch {index + 1}/{len(training)} loss {scalars['generator']:.6f}")
        if self.generator_optimizer not in self.updated_optimizers:
            raise RuntimeError("No generator updates completed in this epoch")
        for scheduler in self.schedulers:
            if scheduler.optimizer in self.updated_optimizers:
                scheduler.step()

    def fit(self, training: DataLoader, validation: dict[str, list[dict]], run: Path) -> None:
        """Train through the target epoch and export the final networks.

        Args:
            training (DataLoader): Shuffled uint8 RGB target patches.
            validation (dict[str, list[dict]]): Cached batches for this rank, grouped by benchmark.
            run (Path): Directory for logs, checkpoints and exported networks.

        Raises:
            RuntimeError: If an entire epoch completes without a generator update.
        """
        training_config = self.config.train
        with ExitStack() as stack:
            if self.use_cuda:
                stack.callback(setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark)
            report = training_writer = None
            if self.context.is_main_process:
                from torch.utils.tensorboard import SummaryWriter

                # Training uses batch steps while validation uses epochs. Purge each timeline independently.
                logs = Path(run, "tensorboard")
                training_writer = stack.enter_context(SummaryWriter(str(Path(logs, "train")), purge_step=self.progress.step + 1))
                writer = stack.enter_context(SummaryWriter(str(logs), purge_step=self.progress.epoch or None))
                report = partial(log_epoch_metrics, add_scalar=writer.add_scalar)
                if self.records.rows:
                    report(self.records.rows[-1])
            executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="srgan-save"))
            pending = None
            while self.progress.epoch < training_config.epochs:
                self.train_epoch(training, training_writer.add_scalar if training_writer else None)
                metrics = self._validate(validation)
                if pending is not None:
                    pending.result()
                pending = self._save_epoch_checkpoint(run, metrics, executor, report=report)
            if pending is not None:
                pending.result()
        if self.context.is_main_process:
            save_weights(Path(run, "generator.pt"), self.eval_generator)
            if self.discriminator is not None:
                save_weights(Path(run, "discriminator.pt"), self.discriminator)

    def _prepare_model(self, name: str, model: Generator | Discriminator) -> tuple[Adam, nn.Module]:
        """Prepare a trainable network and register its checkpoint state.

        Args:
            name (str): Component name used for the model, optimizer and optional scheduler.
            model (Generator | Discriminator): Raw model shared by the optimizer and checkpoints.

        Returns:
            tuple[Adam, nn.Module]: Optimizer and the training-only forward module.
        """
        settings = self.config.optimizer
        model.to(self.device)
        if self.use_cuda:
            model.to(memory_format=torch.channels_last)
        # Validation, EMA and portable weights always use the unwrapped model.
        forward = cast(nn.Module, torch.compile(model)) if self.use_compile else model
        if self.context.distributed:
            devices = [torch.cuda.current_device()] if self.use_cuda else None
            forward = DistributedDataParallel(forward, device_ids=devices, gradient_as_bucket_view=True)
        optimizer = Adam(model.parameters(), lr=settings.lr, eps=settings.eps, fused=self.use_cuda)
        self.components[name] = model
        self.components[f"{name}_optimizer"] = optimizer
        if settings.milestones:
            scheduler = MultiStepLR(optimizer, list(settings.milestones), gamma=settings.gamma)
            self.schedulers.append(scheduler)
            self.components[f"{name}_scheduler"] = scheduler
        return optimizer, forward

    def _optimize(self, loss: torch.Tensor, optimizer: Adam) -> None:
        """Clear gradients, backpropagate one objective and request an optimizer step.

        Args:
            loss (torch.Tensor): Differentiable scalar objective for the selected network.
            optimizer (Adam): Optimizer whose parameters receive the gradients.
        """
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(optimizer)

    def _update_training_state(self) -> None:
        """Advance the scaler and count only the Adam updates that took effect.

        Fused Adam can run its step hook even when AMP rejects a gradient.
        Read both optimizers' actual step counters together after the updates.
        """
        self.scaler.update()
        self.progress.step += 1
        optimizers = [
            optimizer for optimizer in (self.generator_optimizer, self.discriminator_optimizer) if optimizer is not None and optimizer.state
        ]
        if not optimizers:
            return
        counts = torch.stack([next(iter(optimizer.state.values()))["step"] for optimizer in optimizers]).tolist()
        for optimizer, count in zip(optimizers, counts, strict=True):
            if optimizer is self.generator_optimizer and count > self.progress.generator_updates:
                self.progress.generator_updates = int(count)
                if self.ema is not None:
                    self.ema.update_parameters(self.generator)
            elif optimizer is self.discriminator_optimizer and count > self.progress.discriminator_updates:
                self.progress.discriminator_updates = int(count)
            else:
                continue
            self.updated_optimizers.add(optimizer)

    def _train_generator(self, lr: torch.Tensor, gt: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Optimize the generator using the active reconstruction or adversarial objective.

        Args:
            lr (torch.Tensor): Low-resolution input batch.
            gt (torch.Tensor): Matching high-resolution targets.

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]: Generated images and scalar loss terms.
        """
        weights = self.config.loss
        discriminator = self.discriminator
        losses: dict[str, torch.Tensor] = {}
        with torch.autocast(self.device.type, enabled=self.use_cuda):
            sr = self.generator_forward(lr)
            if discriminator is None:
                losses["pixel"] = weights.pixel * F.mse_loss(sr, gt)
                losses["generator"] = losses["pixel"]
            else:
                assert self.content_loss is not None
                sr = sr.clamp(0, 1)
                losses["content"] = weights.content * self.content_loss(sr, gt)
                # Freeze both parameters and BatchNorm statistics for the generator update.
                discriminator.eval().requires_grad_(False)
                logits = discriminator(sr)
                losses["adversarial"] = weights.adversarial * F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
                losses["generator"] = losses["content"] + losses["adversarial"]
        self._optimize(losses["generator"], self.generator_optimizer)
        return sr, losses

    def _train_discriminator(self, gt: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
        """Optimize the classifier on real and detached generated images.

        Args:
            gt (torch.Tensor): Real high-resolution patches.
            fake (torch.Tensor): Detached predictions from the generator update.

        Returns:
            torch.Tensor: Sum of real and fake classification losses.
        """
        assert self.discriminator is not None and self.discriminator_optimizer is not None and self.discriminator_forward is not None
        self.discriminator.train().requires_grad_(True)
        with torch.autocast(self.device.type, enabled=self.use_cuda):
            real_logits, fake_logits = self.discriminator_forward(gt, fake).chunk(2)
            real_loss = F.binary_cross_entropy_with_logits(real_logits, torch.ones_like(real_logits))
            fake_loss = F.binary_cross_entropy_with_logits(fake_logits, torch.zeros_like(fake_logits))
            loss = real_loss + fake_loss
        self._optimize(loss, self.discriminator_optimizer)
        return loss

    def _save_epoch_checkpoint(
        self,
        run: Path,
        metrics: EvaluationResult,
        executor: ThreadPoolExecutor,
        report: Callable[[dict], None] | None = None,
    ) -> Future[None] | None:
        """Record common validation results and publish the epoch's artifacts.

        Args:
            run (Path): Experiment directory for portable weights and the full checkpoint.
            metrics (EvaluationResult): Scores and counts for all benchmarks and their equal-weight means.
            executor (ThreadPoolExecutor): Single background checkpoint writer.
            report (Callable[[dict], None] | None): Log one row after the checkpoint is durable.

        Returns:
            Future[None] | None: Write to await on rank zero before saving another epoch.
        """
        improved = self.progress.finish_epoch(**metrics["mean"])
        if self.context.is_main_process:
            self.records.rows.append(build_epoch_record(self.progress, metrics))
        return save_checkpoint(
            Path(run, "last.pt"),
            self.progress,
            self.components,
            settings=self.settings,
            executor=executor,
            rank=self.context.rank,
            records=self.records,
            improved=improved,
            report=report,
        )

    def _validate(self, validation: dict[str, list[dict]]) -> EvaluationResult:
        """Synchronize exported buffers and score all validation shards.

        Args:
            validation (dict[str, list[dict]]): Local benchmark batches indexed by dataset name.

        Returns:
            EvaluationResult: Global scores after reducing distributed totals.
        """
        # Avoid tuning cuDNN for each benchmark image shape.
        if self.use_cuda:
            torch.backends.cudnn.benchmark = False
        # Local BatchNorm updates can differ. All shards must score the same exported network.
        if self.context.distributed:
            for network in (self.generator, self.discriminator, self.ema):
                if network is None:
                    continue
                for buffer in network.buffers():
                    if buffer.device.type == self.device.type:
                        dist.broadcast(buffer, src=0)
        return evaluate_batches(
            self.eval_generator,
            validation,
            self.config,
            device=self.device,
            lpips_model=self.lpips_model,
            distributed=self.context.distributed,
        )


def _build_generator(model: ModelConfig, resume: Path | None) -> Generator:
    """Construct a fresh generator or initialize it from matching standalone weights.

    Args:
        model (ModelConfig): Architecture and optional starting weights.
        resume (Path | None): Checkpoint supplying the parameters when resuming.

    Returns:
        Generator: Trainable generator with the configured architecture.

    Raises:
        ValueError: If the starting model has a different architecture.
    """
    architecture = {"scale": model.scale, "channels": model.channels, "blocks": model.blocks}
    if resume or not model.initial_weights:
        return Generator(**architecture)
    generator = cast(Generator, load_weights(Path(model.initial_weights)))
    if generator.architecture != architecture:
        raise ValueError("Initial generator architecture does not match the recipe")
    return generator.train()


def train(
    config: Config | str | Path,
    *,
    device: str = "auto",
    output: str | Path = TRAIN_DIR,
    resume: str | Path | None = None,
    initial_weights: str | Path | None = None,
    features: nn.Module | None = None,
) -> Path:
    """Start a new experiment or resume from an epoch boundary.

    Each configured benchmark contributes equally to checkpoint selection.

    Args:
        config (Config | str | Path): Validated recipe or path to a YAML file.
        device (str): CPU, CUDA device or automatic device selection.
        output (str | Path): Parent directory for new experiments.
        resume (str | Path | None): Full training checkpoint. A resumed run
            continues in the checkpoint directory and ignores the output argument.
        initial_weights (str | Path | None): Override the initial generator for a fresh run.
        features (nn.Module | None): Frozen feature extractor to use in
            place of the default VGG19 content network.

    Returns:
        Path: Run directory containing the metrics, checkpoints and exported weights.

    Raises:
        ValueError: If the recipe or snapshot is invalid, the checkpoint is
            incompatible or the target epoch has already been reached.
        RuntimeError: If an epoch finishes without a generator update.
    """
    recipe = load_config(config)
    if initial_weights is not None:
        if resume:
            raise ValueError("Choose either resume or initial_weights")
        recipe = replace(recipe, model=replace(recipe.model, initial_weights=str(initial_weights)))
    if recipe.model.stage == "srgan" and not (resume or recipe.model.initial_weights):
        raise ValueError("Initialize SRGAN with a trained SRResNet generator using --initial-weights or model.initial_weights")
    with training_context(device) as context:
        seed = recipe.train.seed + context.rank
        random.seed(seed)
        torch.manual_seed(seed)
        training, validation, metadata = build_training_data(recipe, context.device, rank=context.rank, world_size=context.world_size)
        checkpoint = Path(resume) if resume else None
        trainer = Trainer(recipe, context, checkpoint, features=features, metadata=metadata)
        if trainer.progress.epoch >= recipe.train.epochs:
            raise ValueError("Set train.epochs higher than the completed epoch to resume")
        run = checkpoint.parent if checkpoint else Path(output, recipe.name, datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        if context.distributed:
            paths = [str(run)]
            dist.broadcast_object_list(paths, src=0)
            run = Path(paths[0])
        if context.is_main_process:
            if checkpoint:
                trainer.records.save_artifacts(run, recipe.evaluation.selection_metric)
            else:
                run.mkdir(parents=True)
            save_run_metadata(
                run, recipe, context, metadata=metadata, backend="inductor" if trainer.use_compile else "eager", epoch=trainer.progress.epoch
            )
        trainer.fit(training, validation, run)
        if context.distributed:
            dist.barrier()
        return run
