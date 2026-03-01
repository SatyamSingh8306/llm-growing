"""
Configuration for Growing LLM system.
Contains all hyperparameters with sensible defaults.
"""

import argparse
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    model_name: str = "gpt2"
    n_positions: int = 1024
    n_heads: int = 12
    n_layer: int = 12
    n_embd: int = 768
    n_inner: Optional[int] = None  # Defaults to 4 * n_embd
    activation_function: str = "gelu"
    resid_dropout: float = 0.0
    embd_dropout: float = 0.0


@dataclass
class GrowthConfig:
    """Growth mechanism configuration."""
    enable_growth: bool = True
    growth_every: int = 500  # Fixed schedule: grow every N steps
    max_growths: int = 3  # Maximum number of growth events
    num_new_blocks: int = 1  # Number of new transformer blocks to add
    growth_trigger: str = "fixed"  # "fixed" or "plateau"
    plateau_patience: int = 10  # For plateau detection
    plateau_threshold: float = 0.01  # Minimum improvement to not be considered plateau
    freeze_old_params: bool = True  # Freeze old parameters after growth
    init_strategy: str = "small_random"  # "small_random" or "copy_attention"


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Data
    dataset_name: str = "c4"
    dataset_config: str = "en"
    train_split: str = "train"
    val_split: str = "validation"
    test_split: str = "test"
    data_dir: str = "./data"
    max_seq_length: int = 128
    batch_size: int = 8
    num_workers: int = 2

    # Optimization
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_steps: int = 100

    # Training loop
    max_steps: int = 2000
    save_every: int = 500
    eval_every: int = 100
    log_every: int = 10

    # Regularization
    use_distillation: bool = False
    distillation_alpha: float = 0.5
    distillation_temperature: float = 2.0
    use_ewc: bool = False
    ewc_lambda: float = 1000.0  # EWC regularization strength
    ewc_fisher_update_every: int = 100


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    eval_batch_size: int = 16
    eval_max_seq_length: int = 512
    metrics: List[str] = field(default_factory=lambda: ["perplexity", "loss"])


@dataclass
class SystemConfig:
    """System configuration."""
    seed: int = 42
    device: str = "cuda"
    output_dir: str = "./output"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    save_checkpoints: bool = True
    use_gradient_checkpointing: bool = False
    mixed_precision: bool = False


@dataclass
class Config:
    """Main configuration container."""
    model: ModelConfig = field(default_factory=ModelConfig)
    growth: GrowthConfig = field(default_factory=GrowthConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    system: SystemConfig = field(default_factory=SystemConfig)

    @classmethod
    def from_args(cls, args: Optional[argparse.Namespace] = None) -> "Config":
        """Create config from command line arguments."""
        if args is None:
            return cls()

        # Update model config
        if hasattr(args, 'model_name'):
            cls.model.model_name = args.model_name

        # Update growth config
        if hasattr(args, 'growth_every'):
            cls.growth.growth_every = args.growth_every
        if hasattr(args, 'max_growths'):
            cls.growth.max_growths = args.max_growths
        if hasattr(args, 'growth_trigger'):
            cls.growth.growth_trigger = args.growth_trigger
        if hasattr(args, 'num_new_blocks'):
            cls.growth.num_new_blocks = args.num_new_blocks
        if hasattr(args, 'enable_growth'):
            cls.growth.enable_growth = args.enable_growth

        # Update training config
        if hasattr(args, 'learning_rate'):
            cls.training.learning_rate = args.learning_rate
        if hasattr(args, 'batch_size'):
            cls.training.batch_size = args.batch_size
        if hasattr(args, 'max_steps'):
            cls.training.max_steps = args.max_steps

        # Update system config
        if hasattr(args, 'output_dir'):
            cls.system.output_dir = args.output_dir
        if hasattr(args, 'seed'):
            cls.system.seed = args.seed
        if hasattr(args, 'device'):
            cls.system.device = args.device

        return cls


def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add command line arguments to parser."""
    # Model arguments
    parser.add_argument("--model_name", type=str, default="gpt2",
                        help="Pretrained model name")

    # Growth arguments
    parser.add_argument("--enable_growth", action="store_true", default=True,
                        help="Enable model growth")
    parser.add_argument("--growth_every", type=int, default=500,
                        help="Grow every N steps")
    parser.add_argument("--max_growths", type=int, default=3,
                        help="Maximum number of growth events")
    parser.add_argument("--growth_trigger", type=str, default="fixed",
                        choices=["fixed", "plateau"],
                        help="Growth trigger type")
    parser.add_argument("--num_new_blocks", type=int, default=1,
                        help="Number of new transformer blocks to add")
    parser.add_argument("--freeze_old_params", action="store_true", default=True,
                        help="Freeze old parameters after growth")
    parser.add_argument("--init_strategy", type=str, default="small_random",
                        choices=["small_random", "copy_attention"],
                        help="Initialization strategy for new blocks")

    # Training arguments
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--max_steps", type=int, default=2000,
                        help="Maximum training steps")

    # Regularization arguments
    parser.add_argument("--use_distillation", action="store_true",
                        help="Use knowledge distillation")
    parser.add_argument("--distillation_alpha", type=float, default=0.5,
                        help="Distillation loss weight")
    parser.add_argument("--distillation_temperature", type=float, default=2.0,
                        help="Distillation temperature")
    parser.add_argument("--use_ewc", action="store_true",
                        help="Use Elastic Weight Consolidation")
    parser.add_argument("--ewc_lambda", type=float, default=1000.0,
                        help="EWC regularization strength")

    # System arguments
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Output directory")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use")
    parser.add_argument("--push_to_hub", action="store_true",
                        help="Push model to Hugging Face Hub")
    parser.add_argument("--hub_model_id", type=str, default=None,
                        help="Hugging Face model ID (e.g., 'username/model-name')")
    parser.add_argument("--hub_token", type=str, default=None,
                        help="Hugging Face token for authentication")
    parser.add_argument("--create_repo", action="store_true",
                        help="Create Hugging Face repo if it doesn't exist")

    return parser


def get_config(args: Optional[argparse.Namespace] = None) -> Config:
    """Get configuration from args or defaults."""
    if args is None:
        parser = argparse.ArgumentParser()
        parser = add_args(parser)
        args = parser.parse_args([])

    config = Config()
    config = update_config_from_args(config, args)
    return config


def update_config_from_args(config: Config, args: argparse.Namespace) -> Config:
    """Update config from args namespace."""
    # Model config
    if hasattr(args, 'model_name'):
        config.model.model_name = args.model_name

    # Growth config
    if hasattr(args, 'enable_growth'):
        config.growth.enable_growth = args.enable_growth
    if hasattr(args, 'growth_every'):
        config.growth.growth_every = args.growth_every
    if hasattr(args, 'max_growths'):
        config.growth.max_growths = args.max_growths
    if hasattr(args, 'growth_trigger'):
        config.growth.growth_trigger = args.growth_trigger
    if hasattr(args, 'num_new_blocks'):
        config.growth.num_new_blocks = args.num_new_blocks
    if hasattr(args, 'freeze_old_params'):
        config.growth.freeze_old_params = args.freeze_old_params
    if hasattr(args, 'init_strategy'):
        config.growth.init_strategy = args.init_strategy

    # Training config
    if hasattr(args, 'learning_rate'):
        config.training.learning_rate = args.learning_rate
    if hasattr(args, 'batch_size'):
        config.training.batch_size = args.batch_size
    if hasattr(args, 'max_steps'):
        config.training.max_steps = args.max_steps
    if hasattr(args, 'use_distillation'):
        config.training.use_distillation = args.use_distillation
    if hasattr(args, 'distillation_alpha'):
        config.training.distillation_alpha = args.distillation_alpha
    if hasattr(args, 'distillation_temperature'):
        config.training.distillation_temperature = args.distillation_temperature
    if hasattr(args, 'use_ewc'):
        config.training.use_ewc = args.use_ewc
    if hasattr(args, 'ewc_lambda'):
        config.training.ewc_lambda = args.ewc_lambda

    # System config
    if hasattr(args, 'output_dir'):
        config.system.output_dir = args.output_dir
    if hasattr(args, 'seed'):
        config.system.seed = args.seed
    if hasattr(args, 'device'):
        config.system.device = args.device

    return config
