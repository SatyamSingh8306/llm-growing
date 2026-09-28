import torch
from run_full_experiments import GrowLLMConfig, load_datasets, GrowLLMModel
from transformers import GPT2LMHeadModel

# configure
config = GrowLLMConfig()
config.train_subset_size = 100
config.val_subset_size = 10

original_loader, new_loader, val_loader, tokenizer = load_datasets(config)

# build model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
base = GPT2LMHeadModel.from_pretrained(config.model_name)
base.to(device)
model = GrowLLMModel(base, config)
# grow a bit for trainable params
model.grow(config.num_new_blocks)
model.to(device)

# fetch one batch from val_loader
batch = next(iter(val_loader))
input_ids = batch['input_ids'].to(device)
attention_mask = batch.get('attention_mask', None)
if attention_mask is not None:
    attention_mask = attention_mask.to(device)

print('batch input_ids shape', input_ids.shape)
print('attention_mask', None if attention_mask is None else attention_mask.shape)

# run forward step by step
with torch.no_grad():
    hidden_states = model.transformer.wte(input_ids)
    print('after wte', hidden_states.shape)
    for idx, block in enumerate(model.transformer.h):
        hidden_states = block(hidden_states, past_key_values=None, use_cache=False)[0]
        print(f'original block {idx}', hidden_states.shape)

    old_hidden = hidden_states.clone()
    for idx, block in enumerate(model.new_blocks):
        hidden_states = block(hidden_states)[0]
        print(f'new block {idx}', hidden_states.shape)
        hidden_states = model.lateral_connections[idx](hidden_states, old_hidden)
        print(f' lateral {idx}', hidden_states.shape)
    hidden_states = model.transformer.ln_f(hidden_states)
    print('after ln_f', hidden_states.shape)

print('forward complete')
