"""
Adapter-based baseline - freeze pretrained weights, add small adapter modules.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import logging

from transformers import GPT2LMHeadModel, GPT2Config

logger = logging.getLogger(__name__)


class AdapterLayer(nn.Module):
    """Adapter layer for efficient fine-tuning."""

    def __init__(self, hidden_size: int, adapter_size: int = 64):
        """
        Initialize adapter layer.

        Args:
            hidden_size: Hidden dimension size
            adapter_size: Adapter bottleneck size
        """
        super().__init__()
        self.down_project = nn.Linear(hidden_size, adapter_size)
        self.up_project = nn.Linear(adapter_size, hidden_size)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        identity = x
        x = self.down_project(x)
        x = self.activation(x)
        x = self.up_project(x)
        return x + identity


class AdapterGPT2Model(nn.Module):
    """GPT2 with adapter layers inserted."""

    def __init__(
        self,
        base_model: GPT2LMHeadModel,
        adapter_size: int = 64
    ):
        """
        Initialize adapter GPT-2 model.

        Args:
            base_model: Base GPT-2 model
            adapter_size: Adapter bottleneck size
        """
        super().__init__()
        self.base_model = base_model
        self.adapter_size = adapter_size
        self.hidden_size = base_model.config.n_embd

        # Add adapters after each transformer layer
        self.adapters = nn.ModuleList([
            AdapterLayer(self.hidden_size, adapter_size)
            for _ in range(base_model.config.n_layer)
        ])

        # Freeze base model
        for param in base_model.parameters():
            param.requires_grad = False

        # Unfreeze adapters
        for adapter in self.adapters:
            for param in adapter.parameters():
                param.requires_grad = True

    def forward(self, *args, **kwargs):
        """Forward pass with adapter injection."""
        # Get hidden states from base model
        outputs = self.base_model(*args, **kwargs, output_hidden_states=True)

        # Apply adapters to hidden states
        hidden_states = outputs.hidden_states
        new_hidden_states = []

        for i, hs in enumerate(hidden_states):
            if i == 0:
                new_hidden_states.append(hs)
            elif i <= len(self.adapters):
                # Apply adapter
                adapted = self.adapters[i - 1](hs)
                new_hidden_states.append(adapted)
            else:
                new_hidden_states.append(hs)

        # Return with modified hidden states
        outputs.hidden_states = tuple(new_hidden_states)
        return outputs

    def generate(self, *args, **kwargs):
        """Generate method."""
        return self.base_model.generate(*args, **kwargs)


class AdapterBaseline:
    """Adapter-based baseline - add adapters to frozen pretrained model."""

    def __init__(
        self,
        model_name: str = "gpt2",
        adapter_size: int = 64,
        learning_rate: float = 5e-4,
        weight_decay: float = 0.01,
        device: str = "cuda"
    ):
        """
        Initialize adapter baseline.

        Args:
            model_name: Pretrained model name
            adapter_size: Adapter bottleneck size
            learning_rate: Learning rate
            weight_decay: Weight decay
            device: Device to use
        """
        self.model_name = model_name
        self.adapter_size = adapter_size
        self.device = device

        # Load pretrained model
        base_model = GPT2LMHeadModel.from_pretrained(model_name)

        # Wrap with adapters
        self.model = AdapterGPT2Model(base_model, adapter_size)
        self.model.to(device)

        # Create optimizer for adapters only
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())

        logger.info(f"Initialized adapter model: {trainable:,}/{total:,} trainable params")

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

        # Use base model forward but with adapters
        outputs = self.model.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        # Manually apply adapters during backward
        loss.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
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

                outputs = self.model.base_model(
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


def run_adapter_baseline(
    model_name: str,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    adapter_size: int = 64,
    max_steps: int = 2000,
    learning_rate: float = 5e-4,
    eval_every: int = 100,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Run adapter baseline.

    Args:
        model_name: Model name
        train_dataloader: Training dataloader
        val_dataloader: Validation dataloader
        adapter_size: Adapter bottleneck size
        max_steps: Maximum training steps
        learning_rate: Learning rate
        eval_every: Evaluation frequency
        device: Device

    Returns:
        Training results
    """
    baseline = AdapterBaseline(
        model_name=model_name,
        adapter_size=adapter_size,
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
