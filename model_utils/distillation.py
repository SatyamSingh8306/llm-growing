"""
Knowledge distillation loss for the Growing LLM system.
Helps preserve knowledge from the original model when growing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class DistillationLoss(nn.Module):
    """Knowledge distillation loss that combines task loss with distillation loss."""

    def __init__(
        self,
        temperature: float = 2.0,
        alpha: float = 0.5,
        reduction: str = "batchmean"
    ):
        """
        Initialize distillation loss.

        Args:
            temperature: Temperature for softening probability distributions
            alpha: Weight for distillation loss (1-alpha for task loss)
            reduction: Reduction method for loss
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.reduction = reduction

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        task_loss: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute combined distillation and task loss.

        Args:
            student_logits: Logits from the student (growing) model
            teacher_logits: Logits from the teacher (original) model
            labels: Ground truth labels (optional, used if task_loss not provided)
            task_loss: Pre-computed task loss (optional)

        Returns:
            Combined loss
        """
        # Compute distillation loss
        distill_loss = self._distillation_loss(student_logits, teacher_logits)

        if task_loss is None and labels is None:
            return distill_loss

        # Compute task loss if not provided
        if task_loss is None:
            if labels is None:
                raise ValueError("Either task_loss or labels must be provided")
            task_loss = F.cross_entropy(
                student_logits.view(-1, student_logits.size(-1)),
                labels.view(-1),
                ignore_index=-100
            )

        # Combine losses
        combined_loss = (1 - self.alpha) * task_loss + self.alpha * distill_loss

        return combined_loss

    def _distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute KL divergence between student and teacher distributions.

        Args:
            student_logits: Logits from student model
            teacher_logits: Logits from teacher model

        Returns:
            Distillation loss
        """
        # Apply temperature scaling
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)

        # Compute KL divergence
        distill_loss = F.kl_div(
            student_soft,
            teacher_soft,
            reduction=self.reduction
        )

        # Scale by temperature squared (standard practice)
        distill_loss = distill_loss * (self.temperature ** 2)

        return distill_loss

    def compute_teacher_output(self, teacher_model, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Get teacher model outputs for distillation.

        Args:
            teacher_model: The teacher (frozen) model
            input_ids: Input token IDs
            attention_mask: Attention mask

        Returns:
            Teacher logits
        """
        teacher_model.eval()
        with torch.no_grad():
            outputs = teacher_model(input_ids=input_ids, attention_mask=attention_mask)
            return outputs.logits


class HiddenStateDistillationLoss(nn.Module):
    """Distillation loss using hidden states instead of logits."""

    def __init__(
        self,
        temperature: float = 2.0,
        alpha: float = 0.5,
        layer_mapping: Optional[dict] = None
    ):
        """
        Initialize hidden state distillation loss.

        Args:
            temperature: Temperature for softening
            alpha: Weight for hidden state loss
            layer_mapping: Mapping from student layers to teacher layers
        """
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.layer_mapping = layer_mapping or {}

    def forward(
        self,
        student_hidden_states: torch.Tensor,
        teacher_hidden_states: torch.Tensor,
        task_loss: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute hidden state distillation loss.

        Args:
            student_hidden_states: Hidden states from student model
            teacher_hidden_states: Hidden states from teacher model
            task_loss: Pre-computed task loss

        Returns:
            Combined loss
        """
        # Use the last hidden state for each
        student_last = student_hidden_states[-1]
        teacher_last = teacher_hidden_states[-1]

        # MSE loss between hidden states
        hidden_loss = F.mse_loss(student_last, teacher_last)

        if task_loss is None:
            return hidden_loss

        return (1 - self.alpha) * task_loss + self.alpha * hidden_loss


def create_distillation_loss(
    use_hidden_states: bool = False,
    temperature: float = 2.0,
    alpha: float = 0.5,
    **kwargs
) -> nn.Module:
    """
    Factory function to create distillation loss.

    Args:
        use_hidden_states: Whether to use hidden state distillation
        temperature: Temperature parameter
        alpha: Alpha parameter
        **kwargs: Additional arguments

    Returns:
        Distillation loss module
    """
    if use_hidden_states:
        return HiddenStateDistillationLoss(
            temperature=temperature,
            alpha=alpha,
            **kwargs
        )
    return DistillationLoss(
        temperature=temperature,
        alpha=alpha,
        **kwargs
    )
