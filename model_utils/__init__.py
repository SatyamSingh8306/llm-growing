"""Model utilities package for Growing LLM system."""

from .growth_operator import (
    GrowthOperator,
    grow_model,
    get_trainable_params,
    get_total_params,
    freeze_all_params,
    unfreeze_all_params,
)
from .growth import (
    GrowLLMConfig,
    GrowLLMModel,
    GPT2GrowableBlock,
    LateralConnection,
    GrowthScheduler,
    apply_growth
)
from .distillation import (
    DistillationLoss,
    KnowledgeDistillation,
    HiddenStateDistillationLoss,
    CrossEntropyWithDistillation,
    create_distillation_loss
)
from .ewc import (
    EWC,
    OnlineEWC,
    EWCRegularizer,
    EmpiricalFisher,
    ElasticWeightConsolidation,
    create_ewc
)

__version__ = "1.0.0"
__author__ = "GrowLLM Team"

__all__ = [
    # GrowthOperator (original)
    "GrowthOperator",
    "grow_model",
    "get_trainable_params",
    "get_total_params",
    "freeze_all_params",
    "unfreeze_all_params",
    # Growth (new)
    "GrowLLMConfig",
    "GrowLLMModel",
    "GPT2GrowableBlock",
    "LateralConnection",
    "GrowthScheduler",
    "apply_growth",
    # Distillation
    "DistillationLoss",
    "KnowledgeDistillation",
    "HiddenStateDistillationLoss",
    "CrossEntropyWithDistillation",
    "create_distillation_loss",
    # EWC
    "EWC",
    "OnlineEWC",
    "EWCRegularizer",
    "EmpiricalFisher",
    "ElasticWeightConsolidation",
    "create_ewc",
]