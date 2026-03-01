"""
Fine-tuning only baseline - no growth, standard fine-tuning.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import logging

from transformers import GPT2LMHeadModel, get_linear_schedule_with_warmup

logger = logging.getLogger(__name__)


class FineTuneBaseline:
    """Fine-tuning baseline - standard fine-tuning without growth."""

    def __init__(
        self,
        model_name: str = "gpt2",
        learning_rate: float = 5e-5,
        weight_decay: float = 0.01,
        warmup_steps: int = 100,
        max_grad_norm: float = 1.0,
        device: str = "cuda"
    ):
        """
        Initialize fine-tuning baseline.

        Args:
            model_name: Pretrained model name
            learning_rate: Learning rate
            weight_decay: Weight decay
            warmup_steps: Warmup steps
            max_grad_norm: Gradient clipping
            device: Device to use
        """
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_grad_norm = max_grad_norm
        self.device = device

        # Load pretrained model
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.to(device)

        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        logger.info(f"Initialized fine-tuning model: {self.count_params():,} params")

    def count_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.model.parameters())

    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """
        Perform training step.

        Args:
            batch: Training batch

        Returns:
            Loss value
        """
        self.model.train()

        input_ids = batch["input_ids"].to(self.device)
        attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(self.device)
        labels = batch.get("labels", input_ids).to(self.device)

        self.optimizer.zero_grad()
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return loss.item()

    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Evaluate on dataset.

        Args:
            dataloader: Data loader

        Returns:
            Metrics dictionary
        """
        self.model.eval()

        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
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

        avg_loss = total_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        return {
            "loss": avg_loss,
            "perplexity": perplexity
        }


def run_finetune_baseline(
    model_name: str,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    max_steps: int = 2000,
    learning_rate: float = 5e-5,
    eval_every: int = 100,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Run fine-tuning baseline.

    Args:
        model_name: Model name
        train_dataloader: Training dataloader
        val_dataloader: Validation dataloader
        max_steps: Maximum training steps
        learning_rate: Learning rate
        eval_every: Evaluation frequency
        device: Device

    Returns:
        Training results
    """
    baseline = FineTuneBaseline(
        model_name=model_name,
        learning_rate=learning_rate,
        device=device
    )

    train_iter = iter(train_dataloader)
    best_val_loss = float('inf')
    step = 0

    while step < max_steps:
        # Get batch
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dataloader)
            batch = next(train_iter)

        # Train
        loss = baseline.train_step(batch)
        step += 1

        # Evaluate
        if step % eval_every == 0:
            val_metrics = baseline.evaluate(val_dataloader)
            logger.info(f"Step {step} | Val loss: {val_metrics['loss']:.4f}, "
                        f"Val perplexity: {val_metrics['perplexity']:.4f}")

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]

    # Final evaluation
    final_metrics = baseline.evaluate(val_dataloader)

    return {
        "final_val_loss": final_metrics["loss"],
        "final_val_perplexity": final_metrics["perplexity"],
        "best_val_loss": best_val_loss
    }
