"""Model utilities package for Growing LLM system."""

from .growth_operator import (
    GrowthOperator,
    grow_model,
    get_trainable_params,
    get_total_params,
    freeze_all_params,
    unfreeze_all_params,
)
from .distillation import DistillationLoss, HiddenStateDistillationLoss, create_distillation_loss
from .ewc import EWC, OnlineEWC, create_ewc

__all__ = [
    "GrowthOperator",
    "grow_model",
    "get_trainable_params",
    "get_total_params",
    "freeze_all_params",
    "unfreeze_all_params",
    "DistillationLoss",
    "HiddenStateDistillationLoss",
    "create_distillation_loss",
    "EWC",
    "OnlineEWC",
    "create_ewc",
]
