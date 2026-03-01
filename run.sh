#!/bin/bash
# Shell script for running Growing LLM experiments

# Default values
MODEL_NAME="gpt2"
GROWTH_EVERY=500
MAX_GROWTHS=3
OUTPUT_DIR="./output"
MAX_STEPS=2000

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model_name)
            MODEL_NAME="$2"
            shift 2
            ;;
        --growth_every)
            GROWTH_EVERY="$2"
            shift 2
            ;;
        --max_growths)
            MAX_GROWTHS="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --max_steps)
            MAX_STEPS="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

echo "Running Growing LLM with:"
echo "  Model: $MODEL_NAME"
echo "  Growth every: $GROWTH_EVERY steps"
echo "  Max growths: $MAX_GROWTHS"
echo "  Output: $OUTPUT_DIR"
echo "  Max steps: $MAX_STEPS"

python main.py \
    --model_name "$MODEL_NAME" \
    --growth_every "$GROWTH_EVERY" \
    --max_growths "$MAX_GROWTHS" \
    --output_dir "$OUTPUT_DIR" \
    --max_steps "$MAX_STEPS" \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --seed 42
