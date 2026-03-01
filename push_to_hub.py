"""
Push model to Hugging Face Hub.
Can be used to push a trained checkpoint or directly push the model.
"""

import argparse
import os
import torch
from transformers import GPT2LMHeadModel, AutoTokenizer, GPT2Config
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def push_checkpoint_to_hub(
    checkpoint_path: str,
    model_id: str,
    token: str = None,
    create_repo: bool = True
):
    """
    Push a checkpoint to Hugging Face Hub.

    Args:
        checkpoint_path: Path to checkpoint file
        model_id: Hugging Face model ID
        token: Hugging Face token
        create_repo: Whether to create repo if not exists
    """
    from huggingface_hub import HfApi, create_repo

    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Get config from checkpoint or use default
    config = checkpoint.get("config", {})

    # Create model
    logger.info("Creating model from checkpoint config...")
    if config:
        model_config = config.get("model", {})
        model_name = model_config.get("model_name", "gpt2")
    else:
        model_name = "gpt2"

    model = GPT2LMHeadModel.from_pretrained(model_name)

    # Load state dict if available
    if "model_state_dict" in checkpoint:
        logger.info("Loading model weights from checkpoint...")
        model.load_state_dict(checkpoint["model_state_dict"])

    # Create repo if needed
    if create_repo:
        logger.info(f"Creating repository {model_id}...")
        create_repo(repo_id=model_id, token=token, repo_type="model", exist_ok=True)

    # Push model
    logger.info("Pushing model to Hub...")
    model.push_to_hub(repo_id=model_id, token=token, commit_message="Upload trained model")

    # Push tokenizer
    logger.info("Pushing tokenizer to Hub...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.push_to_hub(repo_id=model_id, token=token, commit_message="Upload tokenizer")

    logger.info(f"Successfully pushed to https://huggingface.co/{model_id}")


def push_pretrained_to_hub(
    model_name: str = "gpt2",
    model_id: str = None,
    token: str = None,
    create_repo: bool = True
):
    """
    Push a pretrained model to Hugging Face Hub.

    Args:
        model_name: Pretrained model name (e.g., "gpt2", "gpt2-medium")
        model_id: Target model ID on Hub
        token: Hugging Face token
        create_repo: Whether to create repo if not exists
    """
    from huggingface_hub import HfApi, create_repo

    if model_id is None:
        model_id = f"user/{model_name}-pretrained"

    logger.info(f"Pushing {model_name} to {model_id}")

    # Load model and tokenizer
    model = GPT2LMHeadModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Create repo if needed
    if create_repo:
        logger.info(f"Creating repository {model_id}...")
        create_repo(repo_id=model_id, token=token, repo_type="model", exist_ok=True)

    # Push model
    logger.info("Pushing model to Hub...")
    model.push_to_hub(repo_id=model_id, token=token, commit_message="Upload pretrained model")

    # Push tokenizer
    logger.info("Pushing tokenizer to Hub...")
    tokenizer.push_to_hub(repo_id=model_id, token=token, commit_message="Upload tokenizer")

    logger.info(f"Successfully pushed to https://huggingface.co/{model_id}")


def main():
    parser = argparse.ArgumentParser(description="Push model to Hugging Face Hub")

    # Mode selection
    parser.add_argument("--mode", type=str, choices=["checkpoint", "pretrained"],
                        default="pretrained", help="Push mode")

    # Model args
    parser.add_argument("--model_name", type=str, default="gpt2",
                        help="Model name (for pretrained mode)")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Path to checkpoint (for checkpoint mode)")

    # Hub args
    parser.add_argument("--model_id", type=str, required=True,
                        help="Hugging Face model ID (e.g., 'username/model-name')")
    parser.add_argument("--token", type=str, default=None,
                        help="Hugging Face token (or set HF_TOKEN env var)")
    parser.add_argument("--create_repo", action="store_true", default=True,
                        help="Create repo if it doesn't exist")

    args = parser.parse_args()

    # Get token from env if not provided
    if args.token is None:
        args.token = os.environ.get("HF_TOKEN", None)

    if args.mode == "checkpoint":
        if args.checkpoint_path is None:
            raise ValueError("--checkpoint_path is required for checkpoint mode")
        push_checkpoint_to_hub(
            checkpoint_path=args.checkpoint_path,
            model_id=args.model_id,
            token=args.token,
            create_repo=args.create_repo
        )
    else:
        push_pretrained_to_hub(
            model_name=args.model_name,
            model_id=args.model_id,
            token=args.token,
            create_repo=args.create_repo
        )


if __name__ == "__main__":
    main()
