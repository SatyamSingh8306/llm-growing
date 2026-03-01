"""
Growth operator for adding new transformer blocks to GPT-2.
Implements the core growth mechanism for the Growing LLM system.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import logging

from transformers import GPT2Config, GPT2Model

logger = logging.getLogger(__name__)


class GrowthOperator:
    """Operator for growing a GPT-2 model by adding new transformer blocks."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the growth operator.

        Args:
            config: Growth configuration dictionary
        """
        self.config = config
        self.init_strategy = config.get("init_strategy", "small_random")
        self.num_new_blocks = config.get("num_new_blocks", 1)
        self.freeze_old_params = config.get("freeze_old_params", True)
        self.growth_count = 0

    def grow(
        self,
        model: GPT2Model,
        old_params_count: Optional[int] = None
    ) -> tuple[GPT2Model, Dict[str, Any]]:
        """
        Grow the model by adding new transformer blocks.

        Args:
            model: The current GPT-2 model
            old_params_count: Previous parameter count (for logging)

        Returns:
            Tuple of (new model, growth info dict)
        """
        # Get current config
        old_config = model.config

        # Create new config with more layers (use getattr for compatibility)
        new_config = GPT2Config(
            vocab_size=old_config.vocab_size,
            n_positions=getattr(old_config, 'n_positions', 1024),
            n_embd=getattr(old_config, 'n_embd', 768),
            n_layer=old_config.n_layer + self.num_new_blocks,
            n_head=getattr(old_config, 'n_head', 12),
            n_inner=getattr(old_config, 'n_inner', None),
            activation_function=getattr(old_config, 'activation_function', 'gelu'),
            resid_pdrop=getattr(old_config, 'resid_pdrop', 0.0),
            embd_pdrop=getattr(old_config, 'embd_pdrop', 0.0),
            attn_pdrop=getattr(old_config, 'attn_pdrop', 0.0),
            layer_norm_eps=getattr(old_config, 'layer_norm_eps', 1e-5),
            initializer_range=getattr(old_config, 'initializer_range', 0.02),
            use_cache=getattr(old_config, 'use_cache', True),
            bos_token_id=getattr(old_config, 'bos_token_id', None),
            eos_token_id=getattr(old_config, 'eos_token_id', None),
            pad_token_id=getattr(old_config, 'pad_token_id', None),
        )

        # Create new model with more layers
        new_model = GPT2Model(new_config)

        # Copy existing parameters
        self._copy_existing_params(old_model=model, new_model=new_model)

        # Initialize new blocks
        if self.init_strategy == "small_random":
            self._init_new_blocks_small_random(new_model, old_config.n_layer)
        elif self.init_strategy == "copy_attention":
            self._init_new_blocks_copy_attention(new_model, old_config.n_layer)

        # Freeze old parameters if configured
        if self.freeze_old_params:
            self._freeze_old_params(new_model, old_config.n_layer)

        # Log growth info
        new_params_count = sum(p.numel() for p in new_model.parameters())
        growth_info = {
            "growth_count": self.growth_count,
            "old_num_layers": old_config.n_layer,
            "new_num_layers": new_config.n_layer,
            "old_params": old_params_count or sum(p.numel() for p in model.parameters()),
            "new_params": new_params_count,
            "params_added": new_params_count - (old_params_count or sum(p.numel() for p in model.parameters())),
            "init_strategy": self.init_strategy,
        }

        self.growth_count += 1
        logger.info(f"Growth #{self.growth_count}: Added {self.num_new_blocks} new layers. "
                    f"Total params: {new_params_count:,}")

        return new_model, growth_info

    def _copy_existing_params(self, old_model: GPT2Model, new_model: GPT2Model):
        """Copy parameters from old model to corresponding positions in new model."""
        # Get old state dict
        old_state_dict = old_model.state_dict()

        # Copy to new model (only matching keys)
        new_state_dict = new_model.state_dict()
        for key in old_state_dict:
            if key in new_state_dict:
                with torch.no_grad():
                    new_state_dict[key].copy_(old_state_dict[key])

    def _init_new_blocks_small_random(self, model: GPT2Model, num_old_layers: int):
        """Initialize new transformer blocks with small random weights."""
        # Initialize only the new layer parameters
        for i in range(num_old_layers, model.config.n_layer):
            layer = model.h[i]
            # Small random initialization for new blocks
            for param_name, param in layer.named_parameters():
                if param.requires_grad:
                    nn.init.normal_(param, mean=0.0, std=0.02)

    def _init_new_blocks_copy_attention(self, model: GPT2Model, num_old_layers: int):
        """Initialize new blocks by copying attention patterns from last old layer."""
        if num_old_layers == 0:
            self._init_new_blocks_small_random(model, num_old_layers)
            return

        # Get the last old layer as template
        last_layer = model.h[num_old_layers - 1]
        last_state_dict = last_layer.state_dict()

        # Copy attention weights to new layers
        for i in range(num_old_layers, model.config.n_layer):
            new_layer = model.h[i]
            new_state_dict = new_layer.state_dict()

            # Copy attention parameters
            for key in last_state_dict:
                if "attn" in key and key in new_state_dict:
                    with torch.no_grad():
                        new_state_dict[key].copy_(last_state_dict[key])

            # Initialize MLP and LN with small random
            for param_name, param in new_layer.named_parameters():
                if param.requires_grad and "attn" not in param_name:
                    nn.init.normal_(param, mean=0.0, std=0.02)

    def _freeze_old_params(self, model: GPT2Model, num_old_layers: int):
        """Freeze all parameters from original layers."""
        # Freeze embedding
        model.wte.weight.requires_grad = False
        model.wpe.weight.requires_grad = False

        # Freeze all old transformer layers
        for i in range(num_old_layers):
            for param in model.h[i].parameters():
                param.requires_grad = False

        # Freeze final layer norm
        model.ln_f.weight.requires_grad = False
        model.ln_f.bias.requires_grad = False

        logger.info(f"Froze {num_old_layers} original transformer layers")


def grow_model(
    model: GPT2Model,
    config: Dict[str, Any],
    old_params_count: Optional[int] = None
) -> tuple[GPT2Model, Dict[str, Any]]:
    """
    Convenience function to grow a GPT-2 model.

    Args:
        model: The current GPT-2 model
        config: Growth configuration
        old_params_count: Previous parameter count

    Returns:
        Tuple of (new model, growth info dict)
    """
    operator = GrowthOperator(config)
    return operator.grow(model, old_params_count)


def get_trainable_params(model: GPT2Model) -> int:
    """Get count of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_total_params(model: GPT2Model) -> int:
    """Get total count of parameters in the model."""
    return sum(p.numel() for p in model.parameters())


def freeze_all_params(model: GPT2Model):
    """Freeze all parameters in the model."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_all_params(model: GPT2Model):
    """Unfreeze all parameters in the model."""
    for param in model.parameters():
        param.requires_grad = True
