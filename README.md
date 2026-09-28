# Growing LLM

Dynamic model growth for GPT-2 - implements neural plasticity-inspired training that adds new transformer blocks during training while preserving existing knowledge.

## Features

- **Dynamic Growth**: Add new transformer blocks during training
- **Knowledge Preservation**: Freeze original parameters to prevent catastrophic forgetting
- **Growth Triggers**: Fixed schedule or plateau detection
- **Regularization**: Knowledge Distillation and EWC support
- **Benchmark Evaluation**: Compare with base GPT-2 on standard datasets
- **HuggingFace Integration**: Easy upload and sharing

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/growing-llm.git
cd growing-llm

# Install dependencies
pip install torch transformers datasets accelerate huggingface_hub
```

## Quick Start

### Training

```bash
# Default training (GPT-2, 3 growth events, C4 dataset)
python main.py

# Custom training
python main.py \
    --model_name gpt2 \
    --growth_every 500 \
    --max_growths 3 \
    --max_steps 2000 \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --output_dir ./output
```

### Using Shell Script

```bash
bash run.sh
```

## Training Configuration

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_name` | Base model | gpt2 |
| `--growth_every` | Grow every N steps | 500 |
| `--max_growths` | Maximum growth events | 3 |
| `--num_new_blocks` | Blocks per growth | 1 |
| `--growth_trigger` | fixed or plateau | fixed |
| `--freeze_old_params` | Freeze original params | True |
| `--max_steps` | Training steps | 2000 |
| `--batch_size` | Batch size | 8 |
| `--learning_rate` | Learning rate | 5e-5 |

### Regularization Options

```bash
# Knowledge Distillation
python main.py --use_distillation --distillation_alpha 0.5 --distillation_temperature 2.0

# Elastic Weight Consolidation
python main.py --use_ewc --ewc_lambda 1000.0
```

## Evaluation

### Simple Benchmark

```bash
python benchmark.py
```

### Full Benchmark (with visualizations)

```bash
python benchmark_full.py --checkpoint ./output/checkpoints/final.pt --output ./eval_results
```

This generates:
- `perplexity_comparison.png` - Bar chart comparison
- `radar_comparison.png` - Radar chart across benchmarks
- `improvement_chart.png` - Improvement percentage
- `results_table.png` - Summary table
- `benchmark_results.json` - Raw metrics

## Push to HuggingFace Hub

```bash
python push_to_hub.py --mode checkpoint \
    --checkpoint_path ./output/checkpoints/final.pt \
    --model_id aicinema69/gpt2-growing \
    --token YOUR_HF_TOKEN
```

Or set environment variable:
```bash
export HF_TOKEN=your_token
python push_to_hub.py --mode checkpoint \
    --checkpoint_path ./output/checkpoints/final.pt \
    --model_id aicinema69/gpt2-growing
```

## Model Usage

```python
from transformers import GPT2LMHeadModel, AutoTokenizer

# Load from HuggingFace
model = GPT2LMHeadModel.from_pretrained("aicinema69/gpt2-growing")
tokenizer = AutoTokenizer.from_pretrained("aicinema69/gpt2-growing")

# Generate text
input_text = "Once upon a time in a distant land"
inputs = tokenizer(input_text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50, do_sample=True)
print(tokenizer.decode(outputs[0]))
```

## Project Structure

```
growing_llm/
├── config.py                    # Hyperparameters
├── main.py                      # Training entry point
├── run.sh                       # Shell script runner
├── push_to_hub.py               # HuggingFace upload
├── benchmark.py                 # Simple evaluation
├── benchmark_full.py            # Full benchmarks + visuals
├── model_utils/
│   ├── growth_operator.py       # Core growth logic
│   ├── distillation.py          # Knowledge distillation
│   └── ewc.py                   # EWC regularization
├── training/
│   ├── trainer.py               # Training loop
│   └── metrics.py               # Metric tracking
├── data/
│   └── dataloader.py            # Data loading (C4, WikiText, etc.)
└── output/                      # Training outputs
    ├── checkpoints/             # Model checkpoints
    ├── metrics.json             # Training metrics
    └── main.log                 # Training logs
```

## Results

| Metric | Initial | Final | Improvement |
|--------|---------|-------|-------------|
| Val Loss | 6.99 | 2.03 | 71% ↓ |
| Val Perplexity | ~1000 | 7.42 | 99% ↓ |
| Parameters | 124.4M | 145.7M | +17% |

### Growth Events

| Event | Step | Layers | Params |
|-------|------|--------|--------|
| Initial | 0 | 12 | 124.4M |
| 1 | 500 | 13 | 170.1M |
| 2 | 1000 | 14 | 177.2M |
| 3 | 1500 | 15 | 184.3M |

## License

Based on [OpenAI GPT-2 License](https://github.com/openai/gpt-2/blob/master/LICENSE).

## Citation

```bibtex
@misc{growing_llm,
  author = {Satyam Singh},
  title = {Growing LLM: Dynamic Model Growth for Continual Learning},
  year = {2026},
  publisher = {HuggingFace},
  howpublished = {\url{https://huggingface.co/aicinema69/gpt2-growing}}
}
```
