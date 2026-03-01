"""
Evaluation functions for the Growing LLM system.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluator for growing LLM models."""

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda"
    ):
        """
        Initialize evaluator.

        Args:
            model: Model to evaluate
            device: Device to use
        """
        self.model = model
        self.device = device
        self.model.to(device)

    def evaluate(
        self,
        dataloader: DataLoader,
        metrics: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Evaluate on a dataset.

        Args:
            dataloader: Data loader
            metrics: List of metrics to compute

        Returns:
            Dictionary of metric values
        """
        if metrics is None:
            metrics = ["perplexity", "loss"]

        self.model.eval()

        total_loss = 0
        total_tokens = 0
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

                total_loss += outputs.loss.item() * input_ids.size(0)
                total_tokens += input_ids.size(0)
                num_batches += 1

        avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        results = {}
        if "perplexity" in metrics:
            results["perplexity"] = perplexity
        if "loss" in metrics:
            results["loss"] = avg_loss

        return results

    def compute_accuracy(
        self,
        dataloader: DataLoader
    ) -> float:
        """
        Compute token-level accuracy.

        Args:
            dataloader: Data loader

        Returns:
            Accuracy
        """
        self.model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

                # Get predictions
                predictions = outputs.logits.argmax(dim=-1)

                # Shift for next-token prediction
                shift_preds = predictions[..., :-1]
                shift_labels = input_ids[..., 1:]

                # Compare
                mask = shift_labels != 0  # Non-padding tokens
                correct += ((shift_preds == shift_labels) & mask).sum().item()
                total += mask.sum().item()

        return correct / total if total > 0 else 0.0


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    metrics: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Convenience function to evaluate a model.

    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to use
        metrics: Metrics to compute

    Returns:
        Dictionary of metric values
    """
    evaluator = Evaluator(model, device)
    return evaluator.evaluate(dataloader, metrics)
