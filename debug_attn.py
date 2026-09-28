import torch
from transformers import GPT2LMHeadModel

# Load model
model = GPT2LMHeadModel.from_pretrained("gpt2-medium")
model.eval()

# Create dummy input
batch_size, seq_len = 8, 512
input_ids = torch.randint(0, 50257, (batch_size, seq_len))

# Forward pass through transformer
hidden_states = model.transformer.wte(input_ids)
hidden_states = hidden_states + model.transformer.wpe(torch.arange(seq_len, device=model.device).unsqueeze(0))

print(f"hidden_states shape: {hidden_states.shape}")
print(f"hidden_states is contiguous: {hidden_states.is_contiguous()}")

# Test c_attn
block = model.transformer.h[0]
attn = block.attn

print(f"\nblock.attn type: {type(attn).__name__}")
print(f"has c_attn: {hasattr(attn, 'c_attn')}")

# Test c_attn directly
if hasattr(attn, 'c_attn'):
    c_attn_output = attn.c_attn(hidden_states)
    print(f"c_attn output shape: {c_attn_output.shape}")
    print(f"c_attn output ndim: {c_attn_output.ndim}")
    print(f"c_attn output is contiguous: {c_attn_output.is_contiguous()}")

    # Try split
    try:
        split_size = attn.split_size
        print(f"split_size: {split_size}")
        parts = c_attn_output.split(split_size, dim=2)
        print(f"split successful, {len(parts)} parts")
        for i, p in enumerate(parts):
            print(f"  part {i} shape: {p.shape}")
    except Exception as e:
        print(f"split error: {e}")

# Test full block forward
print("\nTesting full block forward...")
try:
    block_output = block(hidden_states, past_key_values=None, use_cache=False)
    print(f"block_output[0] shape: {block_output[0].shape}")
except Exception as e:
    print(f"block forward error: {e}")