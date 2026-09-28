import torch
from transformers import GPT2LMHeadModel
from run_full_experiments import GPT2GrowableBlock, GrowLLMConfig

model = GPT2LMHeadModel.from_pretrained('gpt2-medium')
config = GrowLLMConfig()
template = model.transformer.h[-1]
block = GPT2GrowableBlock(model.config, template)
block.eval()

batch, seq = 2, 5
hidden = torch.randn(batch, seq, model.config.n_embd)
print('input shape', hidden.shape)

try:
    out = block(hidden)
    print('output shape', out[0].shape)
except Exception as e:
    print('exception', e)
    import traceback; traceback.print_exc()
