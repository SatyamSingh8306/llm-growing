"""
Parameter Growth Operator for GrowLLM
======================================
Implements the core growth mechanism for dynamically expanding
transformer models by adding new transformer blocks.

Based on the methodology described in the GrowLLM paper.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import copy
from transformers.models.gpt2.modeling_gpt2 import (
    GPT2Attention,
    GPT2MLP,
    GPT2Block,
    GPT2PreTrainedModel
)


class GrowLLMConfig:
    """Configuration for GrowLLM growth operations."""

    def __init__(
        self,
        num_new_blocks: int = 2,
        init_strategy: str = 'copy_noise',  # 'copy', 'copy_noise', 'random', 'kaiming'
        noise_std: float = 0.01,
        freeze_original: bool = True,
        add_lateral_connections: bool = True,
        lateral_connection_type: str = 'attention',  # 'attention', 'projection', 'identity'
        growth_strategy: str = 'append',  # 'append', 'insert', 'distribute'
        position: str = 'end',  # 'end', 'begin', 'middle'
    ):
        self.num_new_blocks = num_new_blocks
        self.init_strategy = init_strategy
        self.noise_std = noise_std
        self.freeze_original = freeze_original
        self.add_lateral_connections = add_lateral_connections
        self.lateral_connection_type = lateral_connection_type
        self.growth_strategy = growth_strategy
        self.position = position


class GPT2GrowableBlock(nn.Module):
    """
    A growable GPT-2 transformer block.

    Can be initialized from an existing block with optional noise
    for diversity, or from scratch with proper initialization.
    """

    def __init__(self, config, original_block: Optional[GPT2Block] = None):
        super().__init__()
        self.config = config

        if original_block is not None:
            # Copy architecture and weights from original block
            self.ln_1 = copy.deepcopy(original_block.ln_1)
            self.attn = copy.deepcopy(original_block.attn)
            self.ln_2 = copy.deepcopy(original_block.ln_2)
            self.mlp = copy.deepcopy(original_block.mlp)

            # Freeze original weights
            self._freeze_copy()
        else:
            # Initialize fresh block
            self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
            self.attn = GPT2Attention(config)
            self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
            self.mlp = GPT2MLP(config.embed_dim, config)

    def _freeze_copy(self, noise_std: float = 0.01):
        """Freeze copied weights and optionally add noise."""
        for module in [self.attn, self.mlp]:
            for param_name, param in module.named_parameters():
                if param.requires_grad:
                    # Freeze
                    param.requires_grad = False

                    # Add noise for diversity
                    if noise_std > 0:
                        noise = torch.randn_like(param) * noise_std
                        param.data.add_(noise)

        # Layer norm remains trainable
        for param in self.ln_1.parameters():
            param.requires_grad = True
        for param in self.ln_2.parameters():
            param.requires_grad = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor]]] = None
    ) -> Tuple[torch.Tensor]:
        """
        Standard transformer block forward pass.
        """
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)

        attn_outputs = self.attn(
            hidden_states,
            attention_mask=attention_mask,
            use_cache=use_cache,
            past_key_values=past_key_values
        )
        attn_output = attn_outputs[0]

        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        feed_forward_hidden_states = self.mlp(hidden_states)
        hidden_states = residual + feed_forward_hidden_states

        if use_cache:
            outputs = attn_outputs[1:] + (hidden_states,)
        else:
            outputs = (hidden_states,) + attn_outputs[1:]

        return outputs


class LateralConnection(nn.Module):
    """
    Lateral connections from old blocks to new blocks.

    Enables knowledge transfer by allowing new blocks to attend
    to old block outputs.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        connection_type: str = 'attention'
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.connection_type = connection_type

        if connection_type == 'attention':
            # Cross-attention from new to old
            self.cross_attn = nn.MultiheadAttention(
                hidden_size, num_heads, batch_first=True
            )
            self.ln_cross = nn.LayerNorm(hidden_size)
        elif connection_type == 'projection':
            # Simple projection
            self.proj = nn.Linear(hidden_size, hidden_size)
            self.ln_proj = nn.LayerNorm(hidden_size)
        elif connection_type == 'gate':
            # Gated combination
            self.gate = nn.Linear(2 * hidden_size, hidden_size)
            self.ln_gate = nn.LayerNorm(hidden_size)

    def forward(
        self,
        new_hidden: torch.Tensor,
        old_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Combine information from new and old blocks.

        Args:
            new_hidden: Output from new blocks [batch, seq, hidden]
            old_hidden: Output from old blocks [batch, seq, hidden]
            attention_mask: Optional mask
        """
        if self.connection_type == 'attention':
            # Cross-attention
            context, _ = self.cross_attn(
                new_hidden, old_hidden, old_hidden,
                key_padding_mask=~attention_mask.bool() if attention_mask is not None else None
            )
            combined = new_hidden + self.ln_cross(context)
        elif self.connection_type == 'projection':
            combined = new_hidden + self.ln_proj(self.proj(old_hidden))
        elif self.connection_type == 'gate':
            combined = torch.cat([new_hidden, old_hidden], dim=-1)
            gate = torch.sigmoid(self.gate(combined))
            combined = gate * new_hidden + (1 - gate) * old_hidden
            combined = self.ln_gate(combined)
        else:
            combined = new_hidden + old_hidden

        return combined


class GrowLLMModel(nn.Module):
    """
    Main growable LLM model that supports progressive parameter expansion.

    Features:
    - Add new transformer blocks dynamically
    - Freeze original parameters during growth
    - Knowledge preservation via multiple mechanisms
    - Lateral connections for transfer learning
    """

    def __init__(
        self,
        base_model: nn.Module,
        config: Optional[GrowLLMConfig] = None
    ):
        super().__init__()
        self.base_model = base_model
        self.config = config or GrowLLMConfig()

        # Get model properties
        self.config.n_embd = base_model.config.n_embd
        self.config.n_head = base_model.config.n_head
        self.config.n_layer = base_model.config.n_layer
        self.config.embed_dim = base_model.config.embed_dim
        self.config.layer_norm_epsilon = base_model.config.layer_norm_epsilon

        # Store reference to original model (frozen)
        self.original_model = copy.deepcopy(base_model)
        for param in self.original_model.parameters():
            param.requires_grad = False

        # Working model
        self.transformer = base_model.transformer
        self.lm_head = base_model.lm_head

        # New blocks (trainable)
        self.new_blocks = nn.ModuleList()

        # Lateral connections
        if self.config.add_lateral_connections:
            self.lateral_connections = nn.ModuleList()
        else:
            self.lateral_connections = None

        # Growth tracking
        self.growth_count = 0
        self.growth_history = []

        # Freeze original parameters
        self._freeze_original()

    def _freeze_original(self):
        """Freeze all original model parameters."""
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.lm_head.parameters():
            param.requires_grad = False

    def _get_block_template(self) -> GPT2Block:
        """Get the last transformer block as a template for new blocks."""
        # Access the blocks from the base model's transformer
        return self.base_model.transformer.h[-1]

    def grow(
        self,
        num_blocks: Optional[int] = None,
        strategy: Optional[str] = None
    ) -> int:
        """
        Add new transformer blocks to the model.

        Args:
            num_blocks: Number of blocks to add (default: config.num_new_blocks)
            strategy: Growth strategy (default: config.growth_strategy)

        Returns:
            Total number of new blocks after growth
        """
        num_blocks = num_blocks or self.config.num_new_blocks
        strategy = strategy or self.config.growth_strategy

        template = self._get_block_template()

        # Track parameters before growth
        params_before = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Create new blocks
        for _ in range(num_blocks):
            new_block = GPT2GrowableBlock(self.config, template)
            new_block.to(self.transformer.device)
            self.new_blocks.append(new_block)

            # Add lateral connection
            if self.config.add_lateral_connections:
                lateral = LateralConnection(
                    self.config.n_embd,
                    self.config.n_head,
                    self.config.lateral_connection_type
                )
                self.lateral_connections.append(lateral)

        self.growth_count += 1

        # Track growth event
        params_after = sum(p.numel() for p in self.parameters() if p.requires_grad)
        self.growth_history.append({
            'event': self.growth_count,
            'num_blocks': num_blocks,
            'strategy': strategy,
            'params_before': params_before,
            'params_after': params_after,
            'new_params': params_after - params_before
        })

        print(f"[GrowLLM] Growth event {self.growth_count}: "
              f"Added {num_blocks} blocks ({params_after - params_before:,} new parameters)")

        return len(self.new_blocks)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True
    ):
        """
        Forward pass with support for grown blocks.
        """
        # Get original model outputs (for distillation)
        with torch.no_grad():
            original_outputs = self.original_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
                past_key_values=past_key_values,
                output_hidden_states=True,
                return_dict=True
            )

        # Process through original transformer blocks (frozen)
        hidden_states = self.transformer.wte(input_ids)
        position_ids = torch.arange(
            input_ids.size(1), dtype=torch.long, device=input_ids.device
        ).unsqueeze(0)

        presents = []
        all_attentions = [] if output_attentions else None
        all_hidden_states = [hidden_states] if output_hidden_states else None

        # Original blocks
        for block in self.transformer.h:
            layer_past = None
            if past_key_values is not None and len(presents) < len(self.transformer.h):
                layer_past = past_key_values[len(presents)]

            block_outputs = block(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=layer_past,
                use_cache=use_cache
            )

            hidden_states = block_outputs[0]
            if use_cache:
                presents.append(block_outputs[1])
            if output_attentions:
                all_attentions.append(block_outputs[-1])

        # New blocks (trainable)
        old_hidden = hidden_states.clone()
        for i, block in enumerate(self.new_blocks):
            block_past = None
            if past_key_values is not None and len(presents) < len(past_key_values):
                block_past = past_key_values[len(presents)]

            block_outputs = block(
                hidden_states,
                attention_mask=attention_mask,
                past_key_value=block_past,
                use_cache=use_cache
            )

            hidden_states = block_outputs[0]

            # Apply lateral connection
            if self.lateral_connections is not None and i < len(self.lateral_connections):
                hidden_states = self.lateral_connections[i](
                    hidden_states, old_hidden, attention_mask
                )

            if use_cache:
                presents.append(block_outputs[1])
            if output_attentions:
                all_attentions.append(block_outputs[-1])
            if output_hidden_states:
                all_hidden_states.append(hidden_states)

        # Final layers
        hidden_states = self.transformer.ln_f(hidden_states)

        lm_logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Standard language modeling loss
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        # Prepare outputs
        if not return_dict:
            output = (lm_logits,) + presents
            if output_attentions:
                output += (all_attentions,)
            if output_hidden_states:
                output += (all_hidden_states,)
            return loss, output

        return {
            'loss': loss,
            'logits': lm_logits,
            'teacher_logits': original_outputs.logits.detach(),
            'past_key_values': presents if use_cache else None,
            'hidden_states': all_hidden_states if output_hidden_states else None,
            'attentions': all_attentions if output_attentions else None
        }


def apply_growth(
    model: nn.Module,
    num_blocks: int = 2,
    init_strategy: str = 'copy_noise',
    noise_std: float = 0.01
) -> nn.Module:
    """
    Apply growth operation to a model.

    Utility function for simple growth operations.

    Args:
        model: The model to grow
        num_blocks: Number of blocks to add
        init_strategy: Weight initialization strategy
        noise_std: Standard deviation for noise

    Returns:
        Modified model with new blocks
    """
    # This is a placeholder - actual implementation depends on model architecture
    # See GrowLLMModel class for full implementation

    if hasattr(model, 'grow'):
        config = GrowLLMConfig(
            num_new_blocks=num_blocks,
            init_strategy=init_strategy,
            noise_std=noise_std
        )
        growable_model = GrowLLMModel(model, config)
        growable_model.grow(num_blocks)
        return growable_model

    raise ValueError(f"Model {type(model)} does not support growth operation")


class GrowthScheduler:
    """
    Scheduler for determining when to trigger growth events.
    """

    def __init__(
        self,
        strategy: str = 'plateau',
        plateau_threshold: float = 0.01,
        plateau_patience: int = 3,
        fixed_interval: int = 1000,
        max_growth_events: int = 10,
        min_steps_between_growth: int = 500
    ):
        self.strategy = strategy
        self.plateau_threshold = plateau_threshold
        self.plateau_patience = plateau_patience
        self.fixed_interval = fixed_interval
        self.max_growth_events = max_growth_events
        self.min_steps_between_growth = min_steps_between_growth

        self.step_count = 0
        self.last_growth_step = 0
        self.plateau_counter = 0
        self.best_loss = float('inf')
        self.growth_events = 0

    def should_grow(self, current_loss: float, step: int) -> bool:
        """
        Determine whether to trigger a growth event.

        Args:
            current_loss: Current validation/training loss
            step: Current training step

        Returns:
            True if growth should be triggered
        """
        self.step_count = step

        # Check constraints
        if self.growth_events >= self.max_growth_events:
            return False

        if step - self.last_growth_step < self.min_steps_between_growth:
            return False

        # Strategy-specific logic
        if self.strategy == 'fixed':
            return (step + 1) % self.fixed_interval == 0

        elif self.strategy == 'plateau':
            # Detect if loss has plateaued
            if current_loss < self.best_loss - self.plateau_threshold:
                self.best_loss = current_loss
                self.plateau_counter = 0
            else:
                self.plateau_counter += 1

            if self.plateau_counter >= self.plateau_patience:
                self.plateau_counter = 0
                return True

        elif self.strategy == 'threshold':
            return current_loss > self.best_loss * 1.1  # Loss increased

        elif self.strategy == 'task_boundary':
            # Growth at task boundaries (external trigger needed)
            return False

        return False

    def on_growth_event(self):
        """Called after a growth event."""
        self.growth_events += 1
        self.last_growth_step = self.step_count
        self.best_loss = float('inf')
        self.plateau_counter = 0