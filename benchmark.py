"""
Simple benchmark evaluation for Growing LLM.
Compare base GPT-2 vs fine-tuned model.
"""

import torch
from transformers import GPT2LMHeadModel, AutoTokenizer, GPT2Config
from datasets import load_dataset
import math
import json

def load_checkpoint(checkpoint_path, device="cuda"):
    """Load model from checkpoint."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Get config from checkpoint
    config_dict = checkpoint.get("config", {})
    growth_config = config_dict.get("growth", {})

    # Determine number of layers from checkpoint
    state_dict = checkpoint.get("model_state_dict", {})

    # Find max layer number
    max_layer = 11  # Default GPT-2 has 12 layers (0-11)
    for key in state_dict:
        if "transformer.h." in key:
            try:
                layer_num = int(key.split("transformer.h.")[1].split(".")[0])
                max_layer = max(max_layer, layer_num)
            except:
                pass

    num_layers = max_layer + 1
    print(f"Detected {num_layers} layers in checkpoint")

    # Create model with correct number of layers
    from transformers import GPT2Config
    config = GPT2Config(
        n_layer=num_layers,
        n_head=12,
        n_embd=768,
        n_positions=1024
    )
    model = GPT2LMHeadModel(config)

    # Load state dict
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

    return model, tokenizer

def compute_perplexity(model, tokenizer, texts, device):
    """Compute perplexity on text dataset."""
    model.eval()
    total_loss = 0
    total_tokens = 0

    with torch.no_grad():
        for text in texts:
            if not text.strip():
                continue

            inputs = tokenizer(
                text,
                max_length=256,
                truncation=True,
                return_tensors="pt"
            )

            input_ids = inputs["input_ids"].to(device)
            labels = input_ids.clone()

            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss

            total_loss += loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)
    return perplexity, avg_loss

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load WikiText test data
    print("\nLoading WikiText-2-raw-v1...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [x for x in dataset["text"] if x.strip()][:500]  # Use subset for speed

    results = {}

    # Base GPT-2
    print("\n" + "="*50)
    print("Evaluating base GPT-2...")
    print("="*50)
    base_model = GPT2LMHeadModel.from_pretrained("gpt2")
    base_tokenizer = AutoTokenizer.from_pretrained("gpt2")
    base_tokenizer.pad_token = base_tokenizer.eos_token
    base_model.to(device)
    base_model.eval()

    base_ppl, base_loss = compute_perplexity(base_model, base_tokenizer, texts, device)
    print(f"Base GPT-2 - Perplexity: {base_ppl:.2f}, Loss: {base_loss:.4f}")

    results["base_gpt2"] = {
        "perplexity": base_ppl,
        "loss": base_loss
    }

    # Fine-tuned model
    print("\n" + "="*50)
    print("Evaluating Growing LLM...")
    print("="*50)
    ft_model, ft_tokenizer = load_checkpoint("./output/checkpoints/final.pt", device)

    ft_ppl, ft_loss = compute_perplexity(ft_model, ft_tokenizer, texts, device)
    print(f"Growing LLM - Perplexity: {ft_ppl:.2f}, Loss: {ft_loss:.4f}")

    results["growing_llm"] = {
        "perplexity": ft_ppl,
        "loss": ft_loss
    }

    # Summary
    print("\n" + "="*50)
    print("RESULTS SUMMARY")
    print("="*50)
    print(f"\n| Model | Perplexity | Loss |")
    print(f"|-------|------------|------|")
    print(f"| Base GPT-2 | {base_ppl:.2f} | {base_loss:.4f} |")
    print(f"| Growing LLM | {ft_ppl:.2f} | {ft_loss:.4f} |")

    improvement = ((base_ppl - ft_ppl) / base_ppl) * 100
    print(f"\nPerplexity improvement: {improvement:.1f}%")

    # Save results
    with open("./eval_results/benchmark_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to ./eval_results/benchmark_results.json")

if __name__ == "__main__":
    main()
