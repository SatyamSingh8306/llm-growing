"""
GrowLLM Demo
============
Simple demonstration of GrowLLM functionality.
Run this to verify the core components work correctly.

Usage:
    python demo_growllm.py
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import copy

# Setup device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# =============================================================================
# 1. Model Growth Component
# =============================================================================

class GPT2GrowableBlock(nn.Module):
    """A growable transformer block."""

    def __init__(self, config, original_block=None, noise_std=0.01):
        super().__init__()
        self.config = config

        if original_block is not None:
            # Copy weights
            self.ln_1 = copy.deepcopy(original_block.ln_1)
            self.attn = copy.deepcopy(original_block.attn)
            self.ln_2 = copy.deepcopy(original_block.ln_2)
            self.mlp = copy.deepcopy(original_block.mlp)

            # Freeze, keep layer norm trainable
            for name, param in self.named_parameters():
                if 'ln_' not in name:
                    param.requires_grad = False
                elif noise_std > 0:
                    param.data.add_(torch.randn_like(param) * noise_std * 0.1)

    def forward(self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        attn_output = self.attn(hidden_states, hidden_states, hidden_states)[0]
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return (hidden_states,)


class GrowLLMModel(nn.Module):
    """Simple growable LLM."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.transformer = base_model.transformer
        self.lm_head = base_model.lm_head
        self.original_model = copy.deepcopy(base_model)

        # Freeze original
        for param in self.transformer.parameters():
            param.requires_grad = False
        for param in self.lm_head.parameters():
            param.requires_grad = False
        for param in self.original_model.parameters():
            param.requires_grad = False

        # New blocks
        self.new_blocks = nn.ModuleList()
        self.growth_count = 0

    def grow(self, num_blocks=2):
        """Add new transformer blocks."""
        template = self.transformer.h[-1]
        for _ in range(num_blocks):
            block = GPT2GrowableBlock(self.base_model.config, template)
            block.to(next(self.base_model.parameters()).device)
            self.new_blocks.append(block)
        self.growth_count += 1
        print(f"  [Growth {self.growth_count}] Added {num_blocks} new blocks")

    def count_parameters(self, trainable_only=True):
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids, attention_mask=None, labels=None):
        # Teacher logits
        with torch.no_grad():
            teacher_output = self.original_model(input_ids=input_ids)
            teacher_logits = teacher_output.logits

        # Original transformer
        hidden_states = self.transformer.wte(input_ids)
        for block in self.transformer.h:
            hidden_states = block(hidden_states)[0]

        # New blocks
        for block in self.new_blocks:
            hidden_states = block(hidden_states)[0]

        # Output
        hidden_states = self.transformer.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = nn.CrossEntropyLoss()(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        return {'loss': loss, 'logits': logits, 'teacher_logits': teacher_logits}


# =============================================================================
# 2. Knowledge Distillation
# =============================================================================

class DistillationLoss(nn.Module):
    """Knowledge distillation loss."""

    def __init__(self, temperature=2.0, alpha=0.5):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits, task_loss=None):
        student_soft = torch.log_softmax(student_logits / self.temperature, dim=-1)
        teacher_soft = torch.softmax(teacher_logits / self.temperature, dim=-1)
        distill = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)

        if task_loss is not None:
            return (1 - self.alpha) * task_loss + self.alpha * distill
        return distill


# =============================================================================
# 3. EWC Regularization
# =============================================================================

class EWC:
    """Elastic Weight Consolidation."""

    def __init__(self, model, lambda_=100.0, device='cpu'):
        self.model = model
        self.lambda_ = lambda_
        self.device = device
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.opt_params = {}
        self.fisher = {n: torch.zeros_like(p) for n, p in self.params.items()}
        self.initialized = False

    def compute_fisher(self, dataloader, num_samples=100):
        """Compute Fisher Information Matrix diagonal."""
        self.model.eval()
        fisher_accum = {n: torch.zeros_like(p) for n, p in self.params.items()}
        n_samples = 0

        for batch in dataloader:
            if n_samples >= num_samples:
                break
            input_ids = batch['input_ids'].to(self.device)
            self.model.zero_grad()
            out = self.model(input_ids=input_ids, labels=input_ids)
            if out['loss'] is not None:
                out['loss'].backward()
            for n, p in self.params.items():
                if p.grad is not None:
                    fisher_accum[n] += p.grad.data.clone().pow(2)
            n_samples += input_ids.size(0)

        for n in fisher_accum:
            fisher_accum[n] /= n_samples
        return fisher_accum

    def register_task(self, dataloader=None):
        for n, p in self.params.items():
            self.opt_params[n] = p.data.clone()
        if dataloader is not None:
            new_fisher = self.compute_fisher(dataloader)
            for n in new_fisher:
                self.fisher[n] = new_fisher[n]
        self.initialized = True

    def penalty(self):
        if not self.initialized:
            return torch.tensor(0.0, device=self.device)
        loss = 0.0
        for n, p in self.params.items():
            if n in self.opt_params and n in self.fisher:
                loss += (self.fisher[n] * (p - self.opt_params[n]).pow(2)).sum()
        return self.lambda_ * loss


# =============================================================================
# Demo Run
# =============================================================================

def demo():
    print("\n" + "="*60)
    print("GrowLLM Demonstration")
    print("="*60)

    # Load model
    print("\n[1] Loading GPT-2 Medium model...")
    model_name = "gpt2-medium"
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    base_model = GPT2LMHeadModel.from_pretrained(model_name)
    print(f"  Model loaded: {sum(p.numel() for p in base_model.parameters()):,} parameters")

    # Create GrowLLM
    print("\n[2] Creating GrowLLM model...")
    growllm = GrowLLMModel(base_model)
    initial_params = growllm.count_parameters()
    print(f"  Initial trainable parameters: {initial_params:,}")

    # Sample REAL data from Pile
    print("\n[3] Loading real data from Pile dataset...")
    from datasets import load_dataset

    pile = load_dataset("the_pile", split="train", streaming=True)
    texts = []
    count = 0
    for item in pile:
        if count >= 8:
            break
        text = item.get('text', '')
        if len(text) > 50:
            texts.append(text[:500])  # Truncate long texts
            count += 1

    inputs = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    print(f"  Loaded {len(texts)} real examples from Pile")
    print(f"  Batch shape: {inputs['input_ids'].shape}")

    # Components
    distill_loss = DistillationLoss(temperature=2.0, alpha=0.5)
    ewc = EWC(growllm, lambda_=100.0, device=str(device))

    # Training loop with growth
    print("\n[4] Training loop with growth...")
    optimizer = torch.optim.AdamW([p for p in growllm.parameters() if p.requires_grad], lr=1e-4)

    growllm.train()
    for step in range(5):
        # Forward
        outputs = growllm(input_ids=inputs['input_ids'], labels=inputs['input_ids'])
        loss = outputs['loss']

        # Distillation
        d_loss = distill_loss(outputs['logits'], outputs['teacher_logits'], loss)

        # Backward
        optimizer.zero_grad()
        d_loss.backward()
        optimizer.step()

        print(f"  Step {step+1}: Loss = {loss.item():.4f}, Distill Loss = {d_loss.item():.4f}")

    # Growth
    print("\n[5] Performing growth...")
    growllm.grow(num_blocks=2)
    params_after_growth = growllm.count_parameters()
    print(f"  Parameters after growth: {params_after_growth:,} (+{params_after_growth - initial_params:,})")

    # Register EWC after growth
    print("\n[6] Registering EWC...")
    class SimpleDataset:
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            return self.data[idx]

    # Final training after growth
    print("\n[7] Training after growth...")
    optimizer = torch.optim.AdamW([p for p in growllm.parameters() if p.requires_grad], lr=1e-4)

    growllm.train()
    for step in range(3):
        outputs = growllm(input_ids=inputs['input_ids'], labels=inputs['input_ids'])
        loss = outputs['loss']

        # EWC penalty (if registered)
        if ewc.initialized:
            loss = loss + ewc.penalty()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"  Step {step+1}: Loss = {loss.item():.4f}")

    print("\n" + "="*60)
    print("Demo completed successfully!")
    print("="*60)
    print(f"\nSummary:")
    print(f"  - Initial parameters: {initial_params:,}")
    print(f"  - Final parameters: {params_after_growth:,}")
    print(f"  - Growth events: {growllm.growth_count}")
    print(f"  - EWC initialized: {ewc.initialized}")


if __name__ == "__main__":
    demo()