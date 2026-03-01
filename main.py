"""
Main entry point for the Growing LLM system.
"""

import argparse
import logging
import os
import sys
import torch
from huggingface_hub import HfApi, create_repo
import time

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config, add_args, update_config_from_args, get_config
from transformers import GPT2LMHeadModel
from data.dataloader import create_dataloaders
from training.trainer import Trainer


def setup_logging(output_dir: str):
    """Setup logging configuration."""
    os.makedirs(output_dir, exist_ok=True)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)

    # File handler
    file_handler = logging.FileHandler(os.path.join(output_dir, "main.log"))
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)

    # Root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    return root_logger


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    random.seed(seed)


def main():
    """Main function."""
    # Parse arguments
    parser = argparse.ArgumentParser(description="Growing LLM")
    parser = add_args(parser)
    args = parser.parse_args()

    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Setup logging
    setup_logging(output_dir)
    logger = logging.getLogger(__name__)

    # Set seed
    set_seed(args.seed)
    logger.info(f"Set random seed to {args.seed}")

    # Determine device
    device = args.device if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Create config
    config = get_config(args)

    # Convert config to dict for trainer
    config_dict = {
        "model": {
            "model_name": config.model.model_name,
            "n_positions": config.model.n_positions,
            "n_heads": config.model.n_heads,
            "n_layer": config.model.n_layer,
            "n_embd": config.model.n_embd,
            "n_inner": config.model.n_inner,
            "activation_function": config.model.activation_function,
            "resid_dropout": config.model.resid_dropout,
            "embd_dropout": config.model.embd_dropout,
        },
        "growth": {
            "enable_growth": config.growth.enable_growth,
            "growth_every": config.growth.growth_every,
            "max_growths": config.growth.max_growths,
            "num_new_blocks": config.growth.num_new_blocks,
            "growth_trigger": config.growth.growth_trigger,
            "plateau_patience": config.growth.plateau_patience,
            "plateau_threshold": config.growth.plateau_threshold,
            "freeze_old_params": config.growth.freeze_old_params,
            "init_strategy": config.growth.init_strategy,
        },
        "training": {
            "max_steps": config.training.max_steps,
            "learning_rate": config.training.learning_rate,
            "weight_decay": config.training.weight_decay,
            "warmup_steps": config.training.warmup_steps,
            "max_grad_norm": config.training.max_grad_norm,
            "log_every": config.training.log_every,
            "eval_every": config.training.eval_every,
            "save_every": config.training.save_every,
            "batch_size": config.training.batch_size,
            "use_distillation": config.training.use_distillation,
            "distillation_alpha": config.training.distillation_alpha,
            "distillation_temperature": config.training.distillation_temperature,
            "use_ewc": config.training.use_ewc,
            "ewc_lambda": config.training.ewc_lambda,
        },
        "system": {
            "device": device,
            "output_dir": output_dir,
            "checkpoint_dir": os.path.join(output_dir, "checkpoints"),
            "seed": args.seed,
        }
    }

    # Load data
    logger.info(f"Loading {config.training.dataset_name} dataset...")
    dataloaders = create_dataloaders(
        dataset_name=config.training.dataset_name,
        tokenizer_name=config.model.model_name,
        max_length=config.training.max_seq_length,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
        train_sample_size=50000,  # Use 50k samples for training
        val_sample_size=5000     # Use 5k for validation
    )
    train_dataloader = dataloaders["train"]
    val_dataloader = dataloaders["val"]
    logger.info(f"Loaded {len(train_dataloader)} train batches, {len(val_dataloader)} val batches")

    # Load model
    logger.info(f"Loading model: {config.model.model_name}")
    model = GPT2LMHeadModel.from_pretrained(config.model.model_name)
    model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {total_params:,} total params, {trainable_params:,} trainable")

    # Create trainer
    trainer = Trainer(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        config=config_dict,
        device=device,
        output_dir=output_dir,
        checkpoint_dir=os.path.join(output_dir, "checkpoints")
    )

    # Train
    logger.info("Starting training...")
    results = trainer.train()

    logger.info("Training complete!")
    logger.info(f"Final results: {results}")

    # Push to Hugging Face Hub if requested
    if args.push_to_hub:
        hub_model_id = args.hub_model_id
        hub_token = args.hub_token

        if hub_model_id is None:
            logger.error("--hub_model_id is required when --push_to_hub is set")
            return results

        logger.info(f"Pushing model to Hugging Face Hub: {hub_model_id}")

        # Load best or final checkpoint
        checkpoint_path = os.path.join(output_dir, "checkpoints", "final.pt")
        if os.path.exists(checkpoint_path):
            logger.info(f"Loading checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            logger.warning("No checkpoint found, using untrained model")

        # Push to hub
        model.push_to_hub(
            repo_id=hub_model_id,
            token=hub_token,
            commit_message="Upload growing LLM model"
        )

        # Also push tokenizer
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.model.model_name)
        tokenizer.push_to_hub(
            repo_id=hub_model_id,
            token=hub_token,
            commit_message="Upload tokenizer"
        )

        logger.info(f"Model pushed to https://huggingface.co/{hub_model_id}")

    return results


if __name__ == "__main__":
    main()
