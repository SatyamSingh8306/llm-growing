# Growing LLM

A system for dynamically adding new transformer blocks to a pre-trained language model during training, inspired by neural plasticity in the human brain.

## Overview

This implementation allows GPT-2 to grow by adding new transformer layers while freezing old ones, enabling continual learning without catastrophic forgetting.

## Features

- **Growth Mechanisms**: Add new transformer blocks at fixed intervals or upon plateau detection
- **Knowledge Preservation**: Freeze original parameters, train only new ones
- **Regularization**: Optional knowledge distillation and Elastic Weight Consolidation (EWC)
- **Comprehensive Metrics**: Track training, validation, growth events, and scaling analysis

## Installation

```bash
pip install torch transformers datasets
```

## Usage

### Basic Training

```bash
python main.py --model_name gpt2 --growth_every 500 --max_growths 3
```

### With All Options

```bash
python main.py \
    --model_name gpt2 \
    --growth_every 500 \
    --max_growths 3 \
    --growth_trigger fixed \
    --use_distillation \
    --use_ewc \
    --learning_rate 5e-5 \
    --batch_size 8 \
    --max_steps 2000 \
    --output_dir ./output
```

### Using Shell Script

```bash
bash run.sh --model_name gpt2 --growth_every 500 --max_growths 3
```

## Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_name` | Pretrained model name | gpt2 |
| `--growth_every` | Grow every N steps | 500 |
| `--max_growths` | Maximum number of growth events | 3 |
| `--growth_trigger` | Growth trigger type (fixed/plateau) | fixed |
| `--num_new_blocks` | Number of new blocks per growth | 1 |
| `--learning_rate` | Learning rate | 5e-5 |
| `--batch_size` | Batch size | 8 |
| `--max_steps` | Maximum training steps | 2000 |
| `--use_distillation` | Enable knowledge distillation | False |
| `--use_ewc` | Enable EWC regularization | False |

## Architecture

```
growing_llm/
├── config.py                    # Hyperparameters
├── model_utils/
│   ├── growth_operator.py       # Growth logic
│   ├── distillation.py         # Knowledge distillation
│   └── ewc.py                  # EWC regularization
├── training/
│   ├── trainer.py              # Main training loop
│   └── metrics.py               # Metric tracking
├── evaluation/
│   └── evaluator.py            # Evaluation functions
├── data/
│   └── dataloader.py           # Data loading
├── baselines/
│   ├── static_model.py         # Static baseline
│   ├── finetune_only.py        # Fine-tuning baseline
│   └── adapter_baseline.py     # Adapter baseline
├── main.py                     # Entry point
└── run.sh                      # Shell script
```

## Expected Behavior

When running with growth enabled:
- Model should grow (parameters increase) every N steps
- Original task performance should stay stable (knowledge retention)
- New task performance should improve with growth
- Perplexity should not spike dramatically after growth

## Baselines

The system includes three baselines for comparison:
1. **Static Model**: Frozen pretrained model, no fine-tuning
2. **Fine-tuning**: Standard fine-tuning without growth
3. **Adapter**: Add small adapter modules to frozen model
