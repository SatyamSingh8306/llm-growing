import torch
from transformers import GPT2LMHeadModel
from run_full_experiments import GrowLLMConfig, GrowLLMModel

# set up model
base = GPT2LMHeadModel.from_pretrained('gpt2-medium')
config = GrowLLMConfig()
model = GrowLLMModel(base, config)
# simulate initial growth
model.grow(num_blocks=config.num_new_blocks)

def debug_forward(model, input_ids, attention_mask=None):
    batch_size, seq_len = input_ids.shape
    print('input_ids shape', input_ids.shape)
    hidden_states = model.transformer.wte(input_ids)
    print('after wte', hidden_states.shape)
    
    for idx, block in enumerate(model.transformer.h):
        hidden_states = block(hidden_states)[0]
        print(f'after original block {idx}', hidden_states.shape)
    
    old_hidden = hidden_states.clone()
    for i, block in enumerate(model.new_blocks):
        hidden_states = block(hidden_states)[0]
        print(f'after new block {i}', hidden_states.shape)
        if i < len(model.lateral_connections):
            hidden_states = model.lateral_connections[i](hidden_states, old_hidden)
            print(f' after lateral {i}', hidden_states.shape)
    
    hidden_states = model.transformer.ln_f(hidden_states)
    print('after ln_f', hidden_states.shape)
    logits = model.lm_head(hidden_states)
    print('logits', logits.shape)
    return logits

# try with random input
input_ids = torch.randint(0, base.config.vocab_size, (2,10))
entries = debug_forward(model, input_ids)
print('success')
