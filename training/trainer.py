"""
Main training loop for the Growing LLM system.
Handles training, growth triggers, and checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any, Tuple
import logging
import os
import json
from datetime import datetime

from transformers import GPT2Model, GPT2LMHeadModel, get_linear_schedule_with_warmup

from model_utils import GrowthOperator, get_trainable_params, get_total_params
from model_utils.distillation import DistillationLoss
from model_utils.ewc import EWC
from training.metrics import MetricsTracker

logger = logging.getLogger(__name__)


class Trainer:
    """Trainer for Growing LLM with growth mechanisms."""

    def __init__(
        self,
        model: GPT2LMHeadModel,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        config: Dict[str, Any],
        device: str = "cuda",
        output_dir: str = "./output",
        checkpoint_dir: str = "./checkpoints"
    ):
        """
        Initialize trainer.

        Args:
            model: GPT-2 language model
            train_dataloader: Training data loader
            val_dataloader: Validation data loader
            config: Configuration dictionary
            device: Device to use
            output_dir: Output directory
            checkpoint_dir: Checkpoint directory
        """
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.checkpoint_dir = checkpoint_dir

        # Training config
        self.max_steps = config.get("training", {}).get("max_steps", 2000)
        self.learning_rate = config.get("training", {}).get("learning_rate", 5e-5)
        self.weight_decay = config.get("training", {}).get("weight_decay", 0.01)
        self.warmup_steps = config.get("training", {}).get("warmup_steps", 100)
        self.max_grad_norm = config.get("training", {}).get("max_grad_norm", 1.0)
        self.log_every = config.get("training", {}).get("log_every", 10)
        self.eval_every = config.get("training", {}).get("eval_every", 100)
        self.save_every = config.get("training", {}).get("save_every", 500)

        # Growth config
        self.growth_config = config.get("growth", {})
        self.enable_growth = self.growth_config.get("enable_growth", True)
        self.growth_every = self.growth_config.get("growth_every", 500)
        self.max_growths = self.growth_config.get("max_growths", 3)
        self.growth_trigger = self.growth_config.get("growth_trigger", "fixed")
        self.plateau_patience = self.growth_config.get("plateau_patience", 10)
        self.plateau_threshold = self.growth_config.get("plateau_threshold", 0.01)

        # Regularization config
        reg_config = config.get("training", {})
        self.use_distillation = reg_config.get("use_distillation", False)
        self.distillation_alpha = reg_config.get("distillation_alpha", 0.5)
        self.distillation_temperature = reg_config.get("distillation_temperature", 2.0)
        self.use_ewc = reg_config.get("use_ewc", False)
        self.ewc_lambda = reg_config.get("ewc_lambda", 1000.0)

        # Move model to device
        self.model.to(self.device)

        # Initialize optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # Initialize growth operator
        if self.enable_growth:
            self.growth_operator = GrowthOperator(self.growth_config)
        else:
            self.growth_operator = None

        # Initialize distillation (needs teacher model)
        self.distillation_loss = None
        self.teacher_model = None
        if self.use_distillation:
            self._init_distillation()

        # Initialize EWC
        self.ewc = None
        if self.use_ewc:
            self._init_ewc()

        # Initialize metrics tracker
        self.metrics = MetricsTracker(
            output_dir=output_dir,
            log_file="training.log",
            json_file="metrics.json"
        )

        # Training state
        self.global_step = 0
        self.current_params_count = get_total_params(self.model)
        self.growth_count = 0
        self.best_val_loss = float('inf')
        self.plateau_counter = 0

        # Create directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        # Save initial config
        self._save_config()

        logger.info(f"Initialized trainer with {self.current_params_count:,} parameters")
        logger.info(f"Growth enabled: {self.enable_growth}, trigger: {self.growth_trigger}")

    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer for trainable parameters only."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        logger.info(f"Creating optimizer for {len(trainable_params)} trainable parameter groups")

        return optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )

    def _create_scheduler(self):
        """Create learning rate scheduler."""
        return get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.max_steps
        )

    def _init_distillation(self):
        """Initialize distillation components."""
        # Create teacher model (clone of current model)
        self.teacher_model = GPT2LMHeadModel.from_pretrained(
            self.config.get("model", {}).get("model_name", "gpt2")
        )
        self.teacher_model.to(self.device)
        self.teacher_model.eval()

        # Freeze teacher
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        # Create distillation loss
        self.distillation_loss = DistillationLoss(
            temperature=self.distillation_temperature,
            alpha=self.distillation_alpha
        )

        logger.info("Initialized distillation")

    def _init_ewc(self):
        """Initialize EWC regularization."""
        self.ewc = EWC(
            model=self.model,
            ewc_lambda=self.ewc_lambda,
            device=self.device
        )
        logger.info("Initialized EWC")

    def train(self) -> Dict[str, Any]:
        """
        Main training loop.

        Returns:
            Final metrics dictionary
        """
        logger.info(f"Starting training for {self.max_steps} steps")

        self.model.train()

        # Reset dataloader iterator
        train_iter = iter(self.train_dataloader)

        while self.global_step < self.max_steps:
            # Check for growth
            if self.enable_growth and self._should_grow():
                self._perform_growth()

            # Get batch
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_dataloader)
                batch = next(train_iter)

            # Forward pass
            loss = self._training_step(batch)

            # Logging
            if self.global_step % self.log_every == 0:
                perplexity = torch.exp(loss).item()
                lr = self.scheduler.get_last_lr()[0]
                self.metrics.record_training(loss.item(), perplexity, lr)

            # Evaluation
            if self.global_step % self.eval_every == 0:
                val_loss = self.evaluate()
                val_loss_float = float(val_loss)
                val_perplexity = float(torch.exp(torch.tensor(val_loss_float)))
                self.metrics.record_validation(val_loss_float, val_perplexity)

                # Check for plateau if using plateau trigger
                if self.growth_trigger == "plateau":
                    self._check_plateau(val_loss_float)

                # Save best model
                if val_loss_float < self.best_val_loss:
                    self.best_val_loss = val_loss_float
                    self._save_checkpoint("best")

                self.model.train()

            # Checkpointing
            if self.global_step % self.save_every == 0:
                self._save_checkpoint(f"step_{self.global_step}")

            self.global_step += 1
            self.metrics.step()

        # Final evaluation
        final_val_loss = self.evaluate()
        final_val_loss_float = float(final_val_loss)
        self.metrics.record_validation(final_val_loss_float, float(torch.exp(torch.tensor(final_val_loss_float))))

        # Save final model
        self._save_checkpoint("final")

        # Save metrics
        self.metrics.save_json()
        self.metrics.log_summary()

        return self.metrics._compute_summary()

    def _training_step(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Perform a single training step.

        Args:
            batch: Training batch

        Returns:
            Loss value
        """
        # Get inputs
        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
        labels = batch.get("labels", input_ids).to(self.device)

        # Forward pass
        self.model.zero_grad()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        # Apply distillation if enabled
        if self.use_distillation and self.teacher_model is not None:
            with torch.no_grad():
                teacher_outputs = self.teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

            loss = self.distillation_loss(
                student_logits=outputs.logits,
                teacher_logits=teacher_outputs.logits,
                task_loss=loss
            )

        # Apply EWC if enabled
        if self.use_ewc and self.ewc is not None and self.ewc.initialized:
            loss = self.ewc.compute_ewc_loss(loss)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

        # Optimizer step
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad()

        return loss

    def _should_grow(self) -> bool:
        """Check if model should grow based on trigger."""
        if self.growth_count >= self.max_growths:
            return False

        if self.growth_trigger == "fixed":
            return self.global_step > 0 and self.global_step % self.growth_every == 0
        elif self.growth_trigger == "plateau":
            return self.plateau_counter >= self.plateau_patience

        return False

    def _check_plateau(self, val_loss: float):
        """Check for validation loss plateau."""
        if val_loss >= self.best_val_loss - self.plateau_threshold:
            self.plateau_counter += 1
        else:
            self.plateau_counter = 0

    def _perform_growth(self):
        """Perform model growth."""
        logger.info(f"Performing growth at step {self.global_step}")

        # Save pre-growth checkpoint
        self._save_checkpoint(f"pre_growth_{self.growth_count}")

        # Get validation loss before growth
        val_loss_before = self.evaluate() if self.global_step > 0 else float('inf')

        # Perform growth
        gpt2_model = self.model.transformer
        new_gpt2_model, growth_info = self.growth_operator.grow(
            gpt2_model,
            old_params_count=self.current_params_count
        )

        # Update model and move to device
        self.model.transformer = new_gpt2_model
        self.model.to(self.device)

        # Update parameters count
        self.current_params_count = get_total_params(self.model)
        self.growth_count += 1

        # Reset optimizer for new trainable params
        self.optimizer = self._create_optimizer()
        self.scheduler = self._create_scheduler()

        # Update teacher model if using distillation
        if self.use_distillation and self.teacher_model is not None:
            self.teacher_model = GPT2LMHeadModel.from_pretrained(
                self.config.get("model", {}).get("model_name", "gpt2")
            )
            # Copy weights from grown model
            self.teacher_model.transformer = new_gpt2_model
            self.teacher_model.to(self.device)
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad = False

        # Register EWC after growth if enabled
        if self.use_ewc and self.ewc is not None:
            self.ewc.register_task(self.val_dataloader)

        # Get validation loss after growth
        val_loss_after = self.evaluate()

        # Convert tensors to floats for metrics
        val_loss_before_float = val_loss_before.item() if hasattr(val_loss_before, 'item') else val_loss_before
        val_loss_after_float = val_loss_after.item() if hasattr(val_loss_after, 'item') else val_loss_after

        # Record growth metrics
        self.metrics.record_growth(growth_info, val_loss_before_float, val_loss_after_float)
        self.metrics.record_scaling_analysis(
            num_params=self.current_params_count,
            train_loss=0,  # Will be recorded next step
            val_loss=val_loss_after_float,
            train_perplexity=0,
            val_perplexity=float(torch.exp(torch.tensor(val_loss_after_float)))
        )

        # Save post-growth checkpoint
        self._save_checkpoint(f"post_growth_{self.growth_count}")

        logger.info(f"Growth complete: {growth_info['new_num_layers']} layers, "
                    f"{self.current_params_count:,} params")

    def evaluate(self) -> float:
        """
        Evaluate on validation set.

        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in self.val_dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
                labels = batch.get("labels", input_ids).to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                total_loss += outputs.loss.item()
                num_batches += 1

        self.model.train()
        return total_loss / num_batches

    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"{name}.pt")
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "growth_count": self.growth_count,
            "best_val_loss": self.best_val_loss,
            "config": self.config
        }, checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")

    def _save_config(self):
        """Save configuration to file."""
        config_path = os.path.join(self.output_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)


def train(
    model: GPT2LMHeadModel,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    config: Dict[str, Any],
    device: str = "cuda",
    output_dir: str = "./output"
) -> Dict[str, Any]:
    """
    Convenience function to train a growing LLM.

    Args:
        model: GPT-2 language model
        train_dataloader: Training data loader
        val_dataloader: Validation data loader
        config: Configuration dictionary
        device: Device to use
        output_dir: Output directory

    Returns:
        Final metrics dictionary
    """
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config,
        device=device,
        output_dir=output_dir
    )
    return trainer.train()
