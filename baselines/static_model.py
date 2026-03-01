"""
Static model baseline - no growth, no fine-tuning.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional
import logging

from transformers import GPT2LMHeadModel

logger = logging.getLogger(__name__)


class StaticModelBaseline:
    """Static model baseline - frozen pretrained model."""

    def __init__(
        self,
        model_name: str = "gpt2",
        device: str = "cuda"
    ):
        """
        Initialize static model baseline.

        Args:
            model_name: Pretrained model name
            device: Device to use
        """
        self.model_name = model_name
        self.device = device

        # Load pretrained model
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.model.to(device)

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

        logger.info(f"Initialized static model: {self.count_params():,} params")

    def count_params(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.model.parameters())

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


def run_static_baseline(
    model_name: str,
    dataloader: DataLoader,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Run static model baseline.

    Args:
        model_name: Model name
        dataloader: Evaluation dataloader
        device: Device

    Returns:
        Metrics
    """
    baseline = StaticModelBaseline(model_name, device)
    return baseline.evaluate(dataloader)
