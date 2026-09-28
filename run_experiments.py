"""
GrowLLM Main Experiment Runner
==============================
This script runs the complete experimental pipeline for the GrowLLM paper.

Usage:
    python run_experiments.py --config config.json --output_dir experiments/

Dependencies:
    pip install torch transformers datasets numpy pandas matplotlib tqdm
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_linear_schedule_with_warmup
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import json
import os
import copy
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt


class GrowLLMConfig:
    """Configuration for GrowLLM experiments."""
    def __init__(self):
        self.model_name = "gpt2-medium"
        self.num_new_blocks = 2
        self.growth_interval = 1000
        self.max_growth_events = 5
        self.learning_rate = 1e-4
        self.batch_size = 8
        self.temperature = 2.0
        self.alpha_kd = 0.5  # Knowledge distillation weight
        self.beta_ewc = 100  # EWC weight
        self.distillation_subset_size = 50000
        self.eval_interval = 100
        self.num_epochs_per_phase = 3

        # Paths
        self.data_dir = "./data"
        self.output_dir = "./experiments"
        self.figures_dir = "./figures"


class TransformerBlockGrow(nn.Module):
    """A trainable transformer block that can be added during growth."""
    def __init__(self, config, original_block=None):
        super().__init__()
        self.config = config

        if original_block is not None:
            # Copy weights from original block with small noise
            self.ln_1 = copy.deepcopy(original_block.ln_1)
            self.attn = copy.deepcopy(original_block.attn)
            self.ln_2 = copy.deepcopy(original_block.ln_2)
            self.mlp = copy.deepcopy(original_block.mlp)

            # Add small noise for diversity
            self._add_noise()
        else:
            # Initialize fresh (not used, but for completeness)
            from transformers.models.gpt2.modeling_gpt2 import GPT2Block
            self.block = GPT2Block(config)

    def _add_noise(self, std=0.01):
        """Add small Gaussian noise to weights for diversity."""
        for module in [self.ln_1, self.ln_2]:
            for param_name, param in module.named_parameters():
                if param.requires_grad:
                    noise = torch.randn_like(param) * std
                    param.data.add_(noise)

    def forward(self, hidden_states, attention_mask=None, use_cache=False, past_key_values=None):
        # Standard transformer block forward pass
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)

        attn_outputs = self.attn(
            hidden_states,
            attention_mask=attention_mask,
            use_cache=use_cache,
            past_key_values=past_key_values
        )
        attn_output = attn_outputs[0]

        hidden_states = attn_output + residual

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        feed_forward_hidden_states = self.mlp(hidden_states)
        hidden_states = residual + feed_forward_hidden_states

        if use_cache:
            outputs = attn_outputs[1:] + (hidden_states,)
        else:
            outputs = (hidden_states,) + attn_outputs[1:]

        return outputs


class KnowledgeDistillationLoss(nn.Module):
    """Knowledge distillation loss for preserving original model knowledge."""
    def __init__(self, temperature=2.0):
        super().__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits):
        """
        Args:
            student_logits: Logits from the growing model
            teacher_logits: Logits from the original frozen model
        """
        # Soften distributions with temperature
        student_soft = student_logits / self.temperature
        teacher_soft = teacher_logits / self.temperature

        # Apply softmax
        student_probs = torch.log_softmax(student_soft, dim=-1)
        teacher_probs = torch.softmax(teacher_soft, dim=-1)

        # KL divergence
        return self.kl_div(student_probs, teacher_probs)


class EWCRegularizer(nn.Module):
    """Elastic Weight Consolidation regularizer."""
    def __init__(self, model, importance=100.0):
        super().__init__()
        self.model = model
        self.importance = importance
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.importances = {n: torch.zeros_like(p) for n, p in self.params.items()}

    def compute_fisher(self, dataloader, model, device):
        """Compute Fisher information matrix diagonal."""
        model.eval()
        fisher = {n: torch.zeros_like(p) for n, p in self.params.items()}

        for batch in tqdm(dataloader, desc="Computing Fisher Information"):
            inputs = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask', None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            model.zero_grad()
            outputs = model(inputs, attention_mask=attention_mask, labels=inputs)
            loss = outputs.loss
            loss.backward()

            for n, p in self.params.items():
                if p.grad is not None:
                    fisher[n] += p.grad.data.clone() ** 2

        # Average over samples
        num_samples = len(dataloader)
        for n in fisher:
            fisher[n] /= num_samples

        return fisher

    def update_fisher(self, new_fisher):
        """Update Fisher information with exponential moving average."""
        for n in self.importances:
            if n in new_fisher:
                self.importances[n] = 0.9 * self.importances[n] + 0.1 * new_fisher[n]

    def penalty(self):
        """Compute EWC penalty."""
        loss = 0.0
        for n, p in self.params.items():
            if n in self.importances:
                loss += (self.importances[n] * (p - p.data.clone()) ** 2).sum()
        return self.importance * loss


class GrowLLMModel(nn.Module):
    """
    Main GrowLLM model that supports progressive parameter expansion.
    """
    def __init__(self, model_name="gpt2-medium", device="cuda"):
        super().__init__()
        self.device = device
        self.original_model = GPT2LMHeadModel.from_pretrained(model_name)
        self.original_model.eval()
        for param in self.original_model.parameters():
            param.requires_grad = False

        # Working model that will grow
        self.model = copy.deepcopy(self.original_model)

        # Track added blocks
        self.added_blocks = nn.ModuleList()
        self.growth_count = 0

        # Freeze original layers
        self._freeze_original()

    def _freeze_original(self):
        """Freeze all original parameters."""
        for param in self.model.parameters():
            if param.requires_grad:
                param.requires_grad = False

    def grow(self, num_blocks=2):
        """
        Add new transformer blocks to the model.

        Args:
            num_blocks: Number of new blocks to add
        """
        from transformers.models.gpt2.configuration_gpt2 import GPT2Config

        config = self.model.config
        original_blocks = self.model.h

        # Get the last block as template
        last_block = original_blocks[-1]

        for i in range(num_blocks):
            new_block = TransformerBlockGrow(config, original_block=last_block)
            new_block.to(self.device)
            self.added_blocks.append(new_block)

        self.growth_count += 1
        print(f"Growth event {self.growth_count}: Added {num_blocks} new blocks")
        print(f"Total parameters now: {self.count_parameters():,}M")

    def count_parameters(self):
        """Count total trainable parameters in millions."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        """Forward pass supporting growth."""
        batch_size, seq_len = input_ids.shape

        # Process through original model
        outputs = self.original_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        teacher_logits = outputs.logits.detach()

        # Process through growing model
        hidden_states = self.model.transformer.wte(input_ids)
        position_ids = torch.arange(0, seq_len, dtype=torch.long, device=self.device)
        position_ids = position_ids.unsqueeze(0).view(-1, seq_len)

        # Original blocks (frozen)
        for block in self.model.h:
            layer_past = kwargs.get('past_key_values', None)
            outputs_block = block(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=layer_past
            )
            hidden_states = outputs_block[0]

        # Added blocks (trainable)
        for block in self.added_blocks:
            outputs_block = block(hidden_states, attention_mask=attention_mask)
            hidden_states = outputs_block[0]

        # Final layers
        hidden_states = self.model.transformer.ln_f(hidden_states)
        logits = self.model.lm_head(hidden_states)

        # Compute loss if labels provided
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            return loss, logits, teacher_logits
        else:
            return logits, teacher_logits


class TextDataset(Dataset):
    """Dataset for language modeling."""
    def __init__(self, tokenized_texts, block_size=512):
        self.examples = []
        for text in tokenized_texts:
            if len(text) > block_size:
                # Split into chunks
                for i in range(0, len(text), block_size):
                    chunk = text[i:i + block_size]
                    if len(chunk) == block_size:
                        self.examples.append(chunk)
            else:
                self.examples.append(text)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return {'input_ids': torch.tensor(self.examples[idx], dtype=torch.long)}


def evaluate_model(model, dataloader, device):
    """Evaluate model perplexity on a dataset."""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask', None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            outputs = model.model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            total_loss += outputs.loss.item()
            num_batches += 1

    perplexity = torch.exp(torch.tensor(total_loss / num_batches)).item()
    model.train()
    return perplexity


def run_experiment(config: GrowLLMConfig):
    """Run the complete GrowLLM experiment."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directories
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(config.figures_dir, exist_ok=True)

    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Initialize model
    print("Initializing GrowLLM model...")
    model = GrowLLMModel(model_name=config.model_name, device=device)
    print(f"Initial parameters: {model.count_parameters():.2f}M")

    # Load datasets
    print("Loading datasets...")

    # Use a small subset for demonstration
    try:
        # original domain: prefer WikiText, fall back to pile
        try:
            orig = load_dataset("wikitext", "wikitext-103-raw-v1", split="train[:10000]")
            original_texts = orig['text']
        except Exception:
            try:
                orig = load_dataset("EleutherAI/pile", split="train[:10000]")
            except Exception:
                orig = load_dataset("the_pile", split="train[:10000]")
            original_texts = orig['text']
        original_texts = original_texts[: config.distillation_subset_size]

        # CodeSearchNet (new domain for growth)
        code_dataset = load_dataset("code_search_net", "python", split="train[:5000]")
        new_domain_texts = code_dataset['func_code_string'][:5000]

    except Exception as e:
        print(f"Could not load datasets: {e}")
        print("Using synthetic data for demonstration...")
        # Synthetic data for demo
        original_texts = ["This is a sample text for language modeling. " * 100 for _ in range(1000)]
        new_domain_texts = ["def function(x): return x * 2 " * 100 for _ in range(500)]

    # Tokenize datasets
    print("Tokenizing datasets...")

    def tokenize_texts(texts, max_length=512):
        return tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")['input_ids']

    original_tokens = tokenize_texts(original_texts)
    new_domain_tokens = tokenize_texts(new_domain_texts)

    # Create datasets
    original_dataset = TextDataset(original_tokens.tolist())
    new_domain_dataset = TextDataset(new_domain_tokens.tolist())

    original_loader = DataLoader(original_dataset, batch_size=config.batch_size, shuffle=True)
    new_domain_loader = DataLoader(new_domain_dataset, batch_size=config.batch_size, shuffle=True)

    # Knowledge distillation setup
    kd_loss_fn = KnowledgeDistillationLoss(temperature=config.temperature)
    ewc_regularizer = EWCRegularizer(model, importance=config.beta_ewc)

    # Optimizer
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate
    )

    # Training loop
    print("Starting training...")
    results = {
        'train_loss': [],
        'val_perplexity': [],
        'knowledge_retention': [],
        'growth_events': []
    }

    current_step = 0
    max_steps = config.growth_interval * config.max_growth_events

    for growth_event in range(config.max_growth_events + 1):
        print(f"\n{'='*50}")
        print(f"Phase {growth_event}: Training on new domain")
        print(f"{'='*50}")

        # Train on new domain
        model.train()
        for epoch in range(config.num_epochs_per_phase):
            epoch_loss = 0
            num_batches = 0

            for batch in tqdm(new_domain_loader, desc=f"Epoch {epoch+1}"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch.get('attention_mask', None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)

                optimizer.zero_grad()

                # Forward pass
                loss, logits, teacher_logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids
                )

                # Knowledge distillation loss
                if config.alpha_kd > 0:
                    kd_loss = kd_loss_fn(logits, teacher_logits)
                    loss = loss + config.alpha_kd * kd_loss

                # EWC loss (if we have Fisher information)
                if growth_event > 0:
                    ewc_loss = ewc_regularizer.penalty()
                    loss = loss + ewc_loss

                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1
                current_step += 1

                # Evaluate periodically
                if current_step % config.eval_interval == 0:
                    val_ppl = evaluate_model(model, original_loader, device)
                    results['val_perplexity'].append({
                        'step': current_step,
                        'ppl': val_ppl,
                        'growth_event': growth_event
                    })

        # Evaluate on original domain
        val_ppl = evaluate_model(model, original_loader, device)
        print(f"Validation Perplexity after phase {growth_event}: {val_ppl:.2f}")

        # Grow if not at max
        if growth_event < config.max_growth_events:
            model.grow(num_blocks=config.num_new_blocks)

            # Update optimizer for new parameters
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=config.learning_rate
            )

            results['growth_events'].append({
                'event': growth_event + 1,
                'params_before': model.count_parameters() - config.num_new_blocks * 0.05,
                'params_after': model.count_parameters()
            })

    # Save results
    print("\nSaving results...")
    with open(os.path.join(config.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Generate figures
    print("Generating figures...")
    os.system(f"python generate_figures.py --output_dir {config.figures_dir}")

    # Final evaluation
    print("\n" + "="*50)
    print("Final Results Summary")
    print("="*50)
    print(f"Total growth events: {model.growth_count}")
    print(f"Final parameter count: {model.count_parameters():.2f}M")

    if results['val_perplexity']:
        final_ppl = results['val_perplexity'][-1]['ppl']
        initial_ppl = results['val_perplexity'][0]['ppl']
        retention = (initial_ppl / final_ppl) * 100
        print(f"Initial PPL: {initial_ppl:.2f}")
        print(f"Final PPL: {final_ppl:.2f}")
        print(f"Knowledge Retention: {retention:.1f}%")

    print(f"\nResults saved to: {config.output_dir}")
    print(f"Figures saved to: {config.figures_dir}")

    return model, results


def main():
    """Main entry point."""
    config = GrowLLMConfig()
    model, results = run_experiment(config)


if __name__ == "__main__":
    main()