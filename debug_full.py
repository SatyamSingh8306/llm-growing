import logging
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from run_full_experiments import GrowLLMConfig, GrowLLMModel

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# initialize base model and growllm
base = GPT2LMHeadModel.from_pretrained('gpt2-medium')
config = GrowLLMConfig()
model = GrowLLMModel(base, config)
model.eval()

# manually grow once (as trainer would)
model.grow(num_blocks=config.num_new_blocks)

# create dummy batch similar to error
batch = 8
seq = 471
input_ids = torch.randint(0, base.config.vocab_size, (batch, seq))
attention_mask = torch.ones_like(input_ids)

print('calling model with input_ids', input_ids.shape)
outputs = model(input_ids=input_ids, attention_mask=attention_mask)
print('model output loss', outputs['loss'])
