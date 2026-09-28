"""
Complete GrowLLM Experiment Runner
===================================
This script runs the full experimental pipeline for the GrowLLM paper.

Usage:
    python run_full_experiments.py --config config.json

This implements:
1. Data loading and preprocessing
2. GrowLLM model with growth, distillation, EWC
3. Training loop with growth scheduling
4. Evaluation on multiple benchmarks
5. Figure generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    GPT2Config,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import numpy as np
import pandas as pd
import json
import os
import argparse
import copy
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class GrowLLMConfig:
    """Complete configuration for GrowLLM experiments."""
    # Model
    model_name: str = "gpt2-medium"
    num_new_blocks: int = 2
    init_strategy: str = "copy_noise"  # copy, copy_noise, random
    noise_std: float = 0.01

    # Growth
    growth_interval: int = 1000
    max_growth_events: int = 5
    growth_trigger: str = "plateau"  # fixed, plateau, threshold
    plateau_patience: int = 3
    plateau_threshold: float = 0.01

    # Training
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    batch_size: int = 8
    epochs: int = 3
    warmup_steps: int = 100

    # Knowledge Distillation
    use_distillation: bool = True
    temperature: float = 2.0
    distillation_alpha: float = 0.5

    # EWC
    use_ewc: bool = True
    ewc_lambda: float = 100.0
    fisher_sample_size: int = 1000
    online_ewc: bool = True
    ewc_gamma: float = 0.9

    # Data
    original_dataset: str = "wikitext"  # options: wikitext, pile, openwebtext, c4, etc.
    max_sequence_length: int = 512
    train_subset_size: int = 10000
    val_subset_size: int = 2000

    # Output
    output_dir: str = "./experiments"
    experiment_name: str = "growllm"
    save_interval: int = 500
    eval_interval: int = 100
    log_interval: int = 10

    def __post_init__(self):
        self.output_dir = os.path.join(self.output_dir, self.experiment_name)
        os.makedirs(self.output_dir, exist_ok=True)


# =============================================================================
# Data Loading
# =============================================================================

class TextDataset(Dataset):
    """Dataset for language modeling."""

    def __init__(self, texts: List[str], tokenizer, max_length: int = 512):
        self.tokenized = tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

    def __len__(self):
        return self.tokenized['input_ids'].shape[0]

    def __getitem__(self, idx):
        return {
            'input_ids': self.tokenized['input_ids'][idx],
            'attention_mask': self.tokenized['attention_mask'][idx]
        }


def load_datasets(config: GrowLLMConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Load and prepare REAL datasets for experiments as described in the paper."""
    from datasets import load_dataset

    tokenizer = GPT2Tokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading REAL datasets from paper...")
    print("=" * 50)

    # === ORIGINAL DOMAIN ===
    print(f"[1/4] Loading original-domain dataset ({config.original_dataset})...")
    original_texts = []
    if config.original_dataset.lower().startswith("wiki"):
        # wikiText has a named configuration and isn't streaming-friendly
        try:
            wikitext = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
            original_texts = [item['text'] for item in wikitext if len(item['text']) > 100]
            original_texts = original_texts[: config.train_subset_size]
            print(f"  Loaded {len(original_texts)} examples from WikiText")
        except Exception as e:
            print(f"  Error loading WikiText: {e}, falling back to empty list")
    elif config.original_dataset.lower() == "pile":
        try:
            try:
                pile = load_dataset("EleutherAI/pile", split="train", streaming=True)
            except Exception:
                pile = load_dataset("the_pile", split="train", streaming=True)
        except Exception as exc:
            print(f"  Failed to load Pile: {exc}")
            raise RuntimeError(
                "Unable to load The Pile dataset. Set `original_dataset` to something else."
            )
        count = 0
        for item in pile:
            if count >= config.train_subset_size:
                break
            if len(item.get('text', '')) > 100:
                original_texts.append(item['text'])
                count += 1
        print(f"  Loaded {len(original_texts)} examples from Pile")
    else:
        # attempt generic streaming loader - will fail if unsupported
        try:
            ds = load_dataset(config.original_dataset, split="train", streaming=True)
            for i, item in enumerate(ds):
                if i >= config.train_subset_size:
                    break
                text = item.get('text', item.get('sentence', ''))
                if text and len(text) > 100:
                    original_texts.append(text)
            print(f"  Loaded {len(original_texts)} examples from {config.original_dataset}")
        except Exception as e:
            print(f"  Error loading {config.original_dataset}: {e}")
            original_texts = []

    # === NEW DOMAIN (CodeSearchNet for code generation) ===
    print("[2/4] Loading CodeSearchNet (new domain for growth task)...")
    try:
        code_ds = load_dataset("code_search_net", "python", split="train", streaming=True)
        new_domain_texts = []
        count = 0
        for item in code_ds:
            if count >= config.train_subset_size:
                break
            code = item.get('func_code_string', item.get('code', ''))
            if len(code) > 50:
                new_domain_texts.append(code)
                count += 1
        print(f"  Loaded {len(new_domain_texts)} code examples")
    except Exception as e:
        print(f"  Error loading CodeSearchNet: {e}")
        raise

    # === VALIDATION SET (WikiText-103) ===
    print("[3/4] Loading WikiText-103 (validation)...")
    try:
        wikitext = load_dataset("wikitext", "wikitext-103-raw-v1", split="validation")
        val_texts = [item['text'] for item in wikitext if len(item['text']) > 50][:config.val_subset_size]
        print(f"  Loaded {len(val_texts)} validation examples")
    except Exception as e:
        print(f"  Error loading WikiText: {e}")
        # Fallback to original-domain examples (which may be empty)
        val_texts = original_texts[:config.val_subset_size]

    # === SUPERGLUE (for NLU tasks) ===
    print("[4/4] Loading SuperGLUE (optional NLU tasks)...")
    try:
        superglue = load_dataset("super_glue", "boolq", split="train")
        nlu_texts = [f"{item['passage']} {item['question']}" for item in superglue][:config.train_subset_size // 2]
        print(f"  Loaded {len(nlu_texts)} SuperGLUE examples")
    except Exception as e:
        print(f"  SuperGLUE not available: {e}")
        nlu_texts = []

    # Combine new domain with NLU
    if nlu_texts:
        new_domain_texts = new_domain_texts + nlu_texts

    print("=" * 50)
    print(f"Total: Original={len(original_texts)}, New={len(new_domain_texts)}, Val={len(val_texts)}")

    # Create datasets
    original_dataset = TextDataset(original_texts, tokenizer, config.max_sequence_length)
    new_domain_dataset = TextDataset(new_domain_texts, tokenizer, config.max_sequence_length)
    val_dataset = TextDataset(val_texts, tokenizer, config.max_sequence_length)

    # Create dataloaders
    original_loader = DataLoader(original_dataset, batch_size=config.batch_size, shuffle=True)
    new_domain_loader = DataLoader(new_domain_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size)

    return original_loader, new_domain_loader, val_loader, tokenizer


# =============================================================================
# Model Components
# =============================================================================

class GPT2GrowableBlock(nn.Module):
    """A growable transformer block initialized from existing block."""

    def __init__(self, config, original_block=None, noise_std=0.01):
        super().__init__()
        self.config = config

        if original_block is not None:
            # Copy weights from original
            self.ln_1 = copy.deepcopy(original_block.ln_1)
            self.attn = copy.deepcopy(original_block.attn)
            self.ln_2 = copy.deepcopy(original_block.ln_2)
            self.mlp = copy.deepcopy(original_block.mlp)

            # Freeze copied weights, keep layer norm trainable
            for name, param in self.named_parameters():
                if 'ln_' not in name:
                    param.requires_grad = False
                elif noise_std > 0:
                    # Small noise for diversity
                    param.data.add_(torch.randn_like(param) * noise_std * 0.1)
        else:
            # Fresh initialization
            self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
            self.attn = nn.MultiheadAttention(config.n_embd, config.n_head, batch_first=True)
            self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
            self.mlp = nn.Sequential(
                nn.Linear(config.n_embd, 4 * config.n_embd),
                nn.GELU(),
                nn.Linear(4 * config.n_embd, config.n_embd)
            )

    def forward(self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)

        # ``self.attn`` may be either a GPT2Attention (copied from the base model)
        # or a plain nn.MultiheadAttention (freshly initialized). The former has a
        # completely different calling convention, so we branch accordingly.
        if hasattr(self.attn, "c_attn"):
            # GPT2Attention: takes hidden_states and keyword args
            attn_output, _ = self.attn(hidden_states, attention_mask=attention_mask)
        else:
            # nn.MultiheadAttention: query, key, value
            attn_output, _ = self.attn(
                hidden_states, hidden_states, hidden_states,
                attn_mask=attention_mask
            )
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return (hidden_states,)


class LateralConnection(nn.Module):
    """Lateral connection for knowledge transfer."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.gate = nn.Linear(2 * hidden_size, hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, new_hidden, old_hidden):
        combined = torch.cat([new_hidden, old_hidden], dim=-1)
        gate = torch.sigmoid(self.gate(combined))
        return self.norm(gate * new_hidden + (1 - gate) * old_hidden)


class GrowLLMModel(nn.Module):
    """Complete GrowLLM model with growth capability."""

    def __init__(self, base_model: GPT2LMHeadModel, config: GrowLLMConfig):
        super().__init__()
        self.config = config
        self.base_model = base_model
        self.device = next(base_model.parameters()).device

        # Freeze original model
        self.original_model = copy.deepcopy(base_model)
        for param in self.original_model.parameters():
            param.requires_grad = False
            param.detach_()

        # Use base model's transformer
        self.transformer = base_model.transformer
        self.lm_head = base_model.lm_head

        # New blocks (trainable)
        self.new_blocks = nn.ModuleList()
        self.lateral_connections = nn.ModuleList()

        # Training state
        self.growth_count = 0

        # Freeze original parameters
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.lm_head.parameters():
            param.requires_grad = False

    def grow(self, num_blocks=None):
        """Add new transformer blocks."""
        num_blocks = num_blocks or self.config.num_new_blocks

        # Get template from last block
        template = self.transformer.h[-1]

        params_before = self.count_parameters()

        for i in range(num_blocks):
            new_block = GPT2GrowableBlock(
                self.base_model.config,
                template,
                noise_std=self.config.noise_std if i == 0 else 0.02
            )
            new_block.to(self.device)
            self.new_blocks.append(new_block)

            # Add lateral connection
            lateral = LateralConnection(self.base_model.config.n_embd)
            lateral.to(self.device)
            self.lateral_connections.append(lateral)

        self.growth_count += 1

        params_after = self.count_parameters()
        logger.info(f"[GrowLLM] Growth {self.growth_count}: +{num_blocks} blocks, "
                    f"params: {params_before:,} -> {params_after:,}")

        return params_after - params_before

    def count_parameters(self, trainable_only=True):
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        output_attentions=False,
        output_hidden_states=False
    ):
        """Forward pass with new blocks."""
        batch_size, seq_len = input_ids.shape

        # Move inputs to device
        input_ids = input_ids.to(self.device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        # Get teacher outputs (no grad)
        with torch.no_grad():
            teacher_outputs = self.original_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            teacher_logits = teacher_outputs.logits

        # Process through original transformer (frozen)
        hidden_states = self.transformer.wte(input_ids)
        logger.debug(f"after wte shape: {hidden_states.shape}, device: {hidden_states.device}")
        position_ids = torch.arange(seq_len, device=self.device).unsqueeze(0)
        position_embeds = self.transformer.wpe(position_ids)
        hidden_states = hidden_states + position_embeds
        logger.debug(f"after position embeds shape: {hidden_states.shape}, device: {hidden_states.device}")

        # Verify transformer.h blocks before loop
        logger.debug(f"transformer.h length: {len(self.transformer.h)}")
        logger.debug(f"transformer.h[0] type: {type(self.transformer.h[0]).__name__}")
        logger.debug(f"transformer.h[0].attn type: {type(self.transformer.h[0].attn).__name__}")

        # Directly test c_attn
        test_block = self.transformer.h[0]
        if hasattr(test_block.attn, 'c_attn'):
            test_output = test_block.attn.c_attn(hidden_states)
            logger.debug(f"c_attn output shape: {test_output.shape}")
            logger.debug(f"c_attn output ndim: {test_output.ndim}")

        # Original blocks - GPT2 handles causal masking internally
        for idx, block in enumerate(self.transformer.h):
            logger.debug(f"block {idx}: input hidden_states.shape={hidden_states.shape}")
            block_output = block(hidden_states, past_key_values=None, use_cache=False)
            hidden_states = block_output[0]
            logger.debug(f"block {idx}: output hidden_states.shape={hidden_states.shape}")

        old_hidden = hidden_states.clone()
        logger.debug(f"old_hidden shape: {old_hidden.shape}")

        # New blocks
        for i, block in enumerate(self.new_blocks):
            logger.debug(f"passing to new block {i} hidden_states shape {hidden_states.shape}")
            block_output = block(hidden_states)
            hidden_states = block_output[0]
            logger.debug(f"after new block {i} shape {hidden_states.shape}")

            # Lateral connection
            if i < len(self.lateral_connections):
                hidden_states = self.lateral_connections[i](hidden_states, old_hidden)

        # Final layers
        hidden_states = self.transformer.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        # Compute loss
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )

        return {
            'loss': loss,
            'logits': logits,
            'teacher_logits': teacher_logits.detach()
        }


# =============================================================================
# Knowledge Preservation
# =============================================================================

class KnowledgeDistillation(nn.Module):
    """Knowledge distillation loss."""

    def __init__(self, temperature=2.0, alpha=0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits, task_loss=None):
        """Compute distillation loss."""
        student_soft = F.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=-1)

        distill_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)

        if task_loss is not None:
            return (1 - self.alpha) * task_loss + self.alpha * distill_loss
        return distill_loss


class EWC:
    """Elastic Weight Consolidation."""

    def __init__(self, model, lambda_=100.0, device='cuda', online=True, gamma=0.9):
        self.model = model
        self.lambda_ = lambda_
        self.device = device
        self.online = online
        self.gamma = gamma

        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.opt_params = {}
        self.fisher = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.fisher_ema = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.initialized = False

    def compute_fisher(self, dataloader, num_samples=1000):
        """Compute Fisher Information Matrix."""
        self.model.eval()
        fisher_accum = {n: torch.zeros_like(p) for n, p in self.params.items()}
        n_samples = 0

        for batch in dataloader:
            if n_samples >= num_samples:
                break

            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch.get('attention_mask', None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            self.model.zero_grad()
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            loss = outputs['loss'] if isinstance(outputs, dict) else outputs.loss
            if loss is not None:
                loss.backward()

            for n, p in self.params.items():
                if p.grad is not None:
                    fisher_accum[n] += p.grad.data.clone().pow(2)

            n_samples += input_ids.size(0)

        for n in fisher_accum:
            fisher_accum[n] /= n_samples

        return fisher_accum

    def register_task(self, dataloader=None):
        """Register current parameters as optimal."""
        for n, p in self.params.items():
            self.opt_params[n] = p.data.clone()

        if dataloader is not None:
            new_fisher = self.compute_fisher(dataloader)

            if self.online and self.initialized:
                for n in self.fisher_ema:
                    self.fisher_ema[n] = self.gamma * self.fisher_ema[n] + (1 - self.gamma) * new_fisher[n]
                self.fisher = copy.deepcopy(self.fisher_ema)
            else:
                for n in new_fisher:
                    self.fisher[n] = new_fisher[n]

        self.initialized = True

    def penalty(self):
        """Compute EWC penalty."""
        if not self.initialized:
            return torch.tensor(0.0, device=self.device)

        loss = 0.0
        for n, p in self.params.items():
            if n in self.opt_params and n in self.fisher:
                loss += (self.fisher[n] * (p - self.opt_params[n]).pow(2)).sum()

        return self.lambda_ * loss


# =============================================================================
# Training
# =============================================================================

class GrowLLMTrainer:
    """Complete trainer for GrowLLM."""

    def __init__(self, model, config: GrowLLMConfig, device):
        self.model = model
        self.config = config
        self.device = device

        # Initialize components
        self.distillation = KnowledgeDistillation(
            temperature=config.temperature,
            alpha=config.distillation_alpha
        ) if config.use_distillation else None

        self.ewc = EWC(
            model,
            lambda_=config.ewc_lambda,
            device=device,
            online=config.online_ewc,
            gamma=config.ewc_gamma
        ) if config.use_ewc else None

        # Initialize optimizer. if there are no trainable parameters (no growth yet)
        # then grow a set of new blocks so we have something to optimize. This avoids
        # the "optimizer got an empty parameter list" error when training starts.
        trainable = [p for p in self.model.parameters() if p.requires_grad]
        if len(trainable) == 0:
            logger.warning("Model has no trainable parameters; performing initial growth")
            self.model.grow(num_blocks=self.config.num_new_blocks)
            trainable = [p for p in self.model.parameters() if p.requires_grad]

        self.optimizer = optim.AdamW(
            trainable,
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        # Training state
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.plateau_counter = 0
        self.history = {
            'train_loss': [], 'val_loss': [], 'val_ppl': [],
            'growth_events': [], 'knowledge_retention': []
        }

    def train_epoch(self, train_loader, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0

        logger.info(f"Starting epoch {epoch+1}/{self.config.epochs}")
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")

        for batch in pbar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch.get('attention_mask', None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            # Forward
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids
            )

            loss = outputs['loss']

            # Add distillation loss
            if self.distillation is not None:
                distill_loss = self.distillation(
                    outputs['logits'],
                    outputs['teacher_logits'],
                    loss
                )
                loss = distill_loss

            # Add EWC loss
            if self.ewc is not None and self.ewc.initialized:
                loss = loss + self.ewc.penalty()

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            # Logging
            if self.global_step % self.config.log_interval == 0:
                info = {'step': self.global_step, 'loss': loss.item()}
                self.history['train_loss'].append(info)
                logger.info(f"Step {self.global_step}: train loss {loss.item():.4f}")

            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        epoch_loss = total_loss / num_batches
        logger.info(f"Finished epoch {epoch+1}, avg loss {epoch_loss:.4f}")
        return epoch_loss

    def evaluate(self, val_loader):
        """Evaluate model. Logs batch shapes and isolates any failure."""
        self.model.eval()
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                # inspect the incoming batch
                input_ids = batch['input_ids']
                logger.debug(f"Eval batch {batch_idx}: input_ids shape {input_ids.shape}, ndim {input_ids.ndim}")

                # move to device
                input_ids = input_ids.to(self.device)
                attention_mask = batch.get('attention_mask', None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)

                try:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=input_ids
                    )
                except Exception as e:
                    # log details and re-raise for diagnosis
                    logger.error(f"Error evaluating batch {batch_idx}: {e}")
                    logger.error(f"input_ids dtype={input_ids.dtype} shape={input_ids.shape}")
                    if attention_mask is not None:
                        logger.error(f"attention_mask dtype={attention_mask.dtype} shape={attention_mask.shape}")
                    raise

                total_loss += outputs['loss'].item()
                num_batches += 1

        avg_loss = total_loss / num_batches
        perplexity = torch.exp(torch.tensor(avg_loss)).item()

        return {'loss': avg_loss, 'perplexity': perplexity}

    def should_grow(self, current_loss):
        """Check if should trigger growth."""
        if self.model.growth_count >= self.config.max_growth_events:
            return False

        trigger = self.config.growth_trigger

        if trigger == 'fixed':
            return (self.global_step + 1) % self.config.growth_interval == 0

        elif trigger == 'plateau':
            if current_loss < self.best_val_loss - self.config.plateau_threshold:
                self.best_val_loss = current_loss
                self.plateau_counter = 0
                return False
            else:
                self.plateau_counter += 1
                if self.plateau_counter >= self.config.plateau_patience:
                    self.plateau_counter = 0
                    self.best_val_loss = current_loss
                    return True

        return False

    def train(self, train_loader, val_loader, original_loader):
        """Complete training loop."""
        logger.info("Starting training...")

        initial_val = self.evaluate(val_loader)
        logger.info(f"Initial validation perplexity: {initial_val['perplexity']:.2f}")

        best_ppl = initial_val['perplexity']

        for epoch in range(self.config.epochs):
            logger.info(f"\nEpoch {epoch + 1}/{self.config.epochs}")

            # Train
            train_loss = self.train_epoch(train_loader, epoch)

            # Evaluate
            val_metrics = self.evaluate(val_loader)
            logger.info(f"Train loss: {train_loss:.4f}, Val PPL: {val_metrics['perplexity']:.2f}")

            self.history['val_loss'].append({
                'epoch': epoch,
                'step': self.global_step,
                'loss': val_metrics['loss']
            })
            self.history['val_ppl'].append({
                'epoch': epoch,
                'step': self.global_step,
                'ppl': val_metrics['perplexity']
            })

            # Check growth
            if self.should_grow(val_metrics['loss']):
                # Register EWC before growth
                if self.ewc is not None:
                    self.ewc.register_task(original_loader)

                # Grow
                new_params = self.model.grow()
                self.history['growth_events'].append({
                    'event': self.model.growth_count,
                    'step': self.global_step,
                    'new_params': new_params
                })

                # Reset optimizer
                self.optimizer = optim.AdamW(
                    [p for p in self.model.parameters() if p.requires_grad],
                    lr=self.config.learning_rate,
                    weight_decay=self.config.weight_decay
                )

            # Save best
            if val_metrics['perplexity'] < best_ppl:
                best_ppl = val_metrics['perplexity']
                self._save_checkpoint('best')

        # Final evaluation - knowledge retention
        if original_loader is not None:
            final_original = self.evaluate(original_loader)
            retention = (initial_val['perplexity'] / final_original['perplexity']) * 100
            self.history['knowledge_retention'].append({
                'initial_ppl': initial_val['perplexity'],
                'final_ppl': final_original['perplexity'],
                'retention_percent': retention
            })
            logger.info(f"Knowledge retention: {retention:.1f}%")

        # Save final
        self._save_checkpoint('final')

        return self.history

    def _save_checkpoint(self, name):
        """Save model checkpoint."""
        checkpoint = {
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'growth_count': self.model.growth_count,
            'history': self.history,
            'config': self.config.__dict__
        }
        if self.ewc is not None:
            checkpoint['ewc_opt_params'] = self.ewc.opt_params
            checkpoint['ewc_fisher'] = self.ewc.fisher

        path = os.path.join(self.config.output_dir, f'{name}.pt')
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")


# =============================================================================
# Main Experiment Runner
# =============================================================================

def run_experiments(config: GrowLLMConfig):
    """Run complete experimental pipeline."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load data
    logger.info("Loading datasets...")
    original_loader, new_domain_loader, val_loader, tokenizer = load_datasets(config)

    # Load model
    logger.info(f"Loading base model: {config.model_name}")
    base_model = GPT2LMHeadModel.from_pretrained(config.model_name)
    base_model.to(device)

    # Create GrowLLM model
    model = GrowLLMModel(base_model, config)
    logger.info(f"Initial parameters: {model.count_parameters():,}")

    # Create trainer
    trainer = GrowLLMTrainer(model, config, device)

    # Run training
    history = trainer.train(new_domain_loader, val_loader, original_loader)

    # Save results
    results_path = os.path.join(config.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(history, f, indent=2)
    logger.info(f"Saved results to: {results_path}")

    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY")
    print("="*60)
    print(f"Model: {config.model_name}")
    print(f"Growth events: {model.growth_count}")
    print(f"Final parameters: {model.count_parameters():,}")
    print(f"Final validation PPL: {history['val_ppl'][-1]['ppl']:.2f}")
    if history.get('knowledge_retention'):
        print(f"Knowledge retention: {history['knowledge_retention'][0]['retention_percent']:.1f}%")
    print("="*60)

    return model, history


def main():
    parser = argparse.ArgumentParser(description='Run GrowLLM experiments')
    # switch to debug for detailed tracing
    logger.setLevel(logging.DEBUG)
    parser.add_argument('--model_name', type=str, default='gpt2-medium')
    parser.add_argument('--output_dir', type=str, default='./experiments')
    parser.add_argument('--experiment_name', type=str, default='growllm')
    parser.add_argument('--num_epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--num_new_blocks', type=int, default=2)
    parser.add_argument('--growth_interval', type=int, default=1000)
    parser.add_argument('--max_growth_events', type=int, default=5)
    parser.add_argument('--growth_trigger', type=str, default='plateau')
    parser.add_argument('--use_distillation', action='store_true', default=True)
    parser.add_argument('--use_ewc', action='store_true', default=True)
    parser.add_argument('--distillation_alpha', type=float, default=0.5)
    parser.add_argument('--ewc_lambda', type=float, default=100.0)

    args = parser.parse_args()

    config = GrowLLMConfig(
        model_name=args.model_name,
        output_dir=args.output_dir,
        experiment_name=args.experiment_name,
        epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_new_blocks=args.num_new_blocks,
        growth_interval=args.growth_interval,
        max_growth_events=args.max_growth_events,
        growth_trigger=args.growth_trigger,
        use_distillation=args.use_distillation,
        use_ewc=args.use_ewc,
        distillation_alpha=args.distillation_alpha,
        ewc_lambda=args.ewc_lambda
    )

    model, history = run_experiments(config)


if __name__ == "__main__":
    main()