"""
Evaluation script to compare base GPT-2 with fine-tuned Growing LLM.
"""

import argparse
import torch
from transformers import GPT2LMHeadModel, AutoTokenizer
from datasets import load_dataset
import math
import json
import os

def load_model_and_tokenizer(model_name, device="cuda"):
    """Load model and tokenizer."""
    model = GPT2LMHeadModel.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    model.eval()
    return model, tokenizer

def compute_perplexity(model, tokenizer, dataset, device, max_samples=500):
    """Compute perplexity on a text dataset."""
    model.eval()
    total_loss = 0
    total_tokens = 0
    count = 0

    with torch.no_grad():
        for example in dataset:
            if count >= max_samples:
                break

            text = example["text"]
            if not text.strip():
                continue

            inputs = tokenizer(
                text,
                max_length=512,
                truncation=True,
                return_tensors="pt"
            )

            input_ids = inputs["input_ids"].to(device)
            labels = input_ids.clone()

            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss

            total_loss += loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)
            count += 1

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)
    return perplexity, avg_loss

def evaluate_lambada(model, tokenizer, device):
    """Evaluate on LAMBADA dataset (blank fill)."""
    from datasets import load_dataset

    dataset = load_dataset("lambada", split="test[:1000]")  # Use subset
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for example in dataset:
            text = example["text"]
            # Get last word as target
            words = text.split()
            if len(words) < 5:
                continue

            target_word = words[-1]
            context = " ".join(words[:-1])

            inputs = tokenizer(context, return_tensors="pt").to(device)

            # Get top prediction
            outputs = model.generate(
                **inputs,
                max_new_tokens=1,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

            predicted = tokenizer.decode(outputs[0]).split()[-1]

            if predicted.strip().lower() == target_word.lower():
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    return accuracy

def evaluate_piqa(model, tokenizer, device):
    """Evaluate on PIQA dataset."""
    from datasets import load_dataset

    dataset = load_dataset("piqa", split="validation[:500]")  # Use subset

    correct = 0
    total = 0

    with torch.no_grad():
        for example in dataset:
            goal = example["goal"]
            sol1 = example["sol1"][0] if isinstance(example["sol1"], list) else example["sol1"]
            sol2 = example["sol2"][0] if isinstance(example["sol2"], list) else example["sol2"]
            label = example.get("label", 0)

            # Score both solutions
            inputs1 = tokenizer(goal + " " + sol1, return_tensors="pt").to(device)
            inputs2 = tokenizer(goal + " " + sol2, return_tensors="pt").to(device)

            loss1 = model(**inputs1, labels=inputs1["input_ids"]).loss
            loss2 = model(**inputs2, labels=inputs2["input_ids"]).loss

            if loss1 < loss2:
                pred = 0
            else:
                pred = 1

            if pred == label:
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    return accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="openai-community/gpt2")
    parser.add_argument("--finetuned_model", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="./eval_results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("="*60)
    print("MODEL COMPARISON EVALUATION")
    print("="*60)

    results = {}

    # Load models
    print("\nLoading base model...")
    base_model, base_tokenizer = load_model_and_tokenizer(args.base_model, args.device)

    print("Loading fine-tuned model...")
    ft_model, ft_tokenizer = load_model_and_tokenizer(args.finetuned_model, args.device)

    # WikiText perplexity
    print("\n" + "="*40)
    print("Evaluating on WikiText-2...")
    print("="*40)

    wikitext = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    wikitext_texts = [{"text": x} for x in wikitext["text"] if x.strip()]

    base_ppl, base_loss = compute_perplexity(base_model, base_tokenizer, wikitext_texts, args.device)
    ft_ppl, ft_loss = compute_perplexity(ft_model, ft_tokenizer, wikitext_texts, args.device)

    print(f"Base model - Loss: {base_loss:.4f}, Perplexity: {base_ppl:.2f}")
    print(f"Fine-tuned - Loss: {ft_loss:.4f}, Perplexity: {ft_ppl:.2f}")
    print(f"Improvement: {((base_ppl - ft_ppl) / base_ppl * 100):.1f}%")

    results["wikitext"] = {
        "base": {"perplexity": base_ppl, "loss": base_loss},
        "finetuned": {"perplexity": ft_ppl, "loss": ft_loss},
        "improvement_percent": (base_ppl - ft_ppl) / base_ppl * 100
    }

    # LAMBADA
    print("\n" + "="*40)
    print("Evaluating on LAMBADA...")
    print("="*40)

    try:
        base_lambada = evaluate_lambada(base_model, base_tokenizer, args.device)
        ft_lambada = evaluate_lambada(ft_model, ft_tokenizer, args.device)

        print(f"Base model accuracy: {base_lambada:.2%}")
        print(f"Fine-tuned accuracy: {ft_lambada:.2%}")

        results["lambada"] = {
            "base": {"accuracy": base_lambada},
            "finetuned": {"accuracy": ft_lambada}
        }
    except Exception as e:
        print(f"LAMBADA evaluation skipped: {e}")

    # PIQA
    print("\n" + "="*40)
    print("Evaluating on PIQA...")
    print("="*40)

    try:
        base_piqa = evaluate_piqa(base_model, base_tokenizer, args.device)
        ft_piqa = evaluate_piqa(ft_model, ft_tokenizer, args.device)

        print(f"Base model accuracy: {base_piqa:.2%}")
        print(f"Fine-tuned accuracy: {ft_piqa:.2%}")

        results["piqa"] = {
            "base": {"accuracy": base_piqa},
            "finetuned": {"accuracy": ft_piqa}
        }
    except Exception as e:
        print(f"PIQA evaluation skipped: {e}")

    # Save results
    output_path = os.path.join(args.output_dir, "comparison_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Results saved to: {output_path}")

    # Summary table
    print("\n| Benchmark | Base Model | Fine-tuned |")
    print("|-----------|-------------|-------------|")
    if "wikitext" in results:
        print(f"| WikiText PPL | {results['wikitext']['base']['perplexity']:.2f} | {results['wikitext']['finetuned']['perplexity']:.2f} |")
    if "lambada" in results:
        print(f"| LAMBADA | {results['lambada']['base']['accuracy']:.2%} | {results['lambada']['finetuned']['accuracy']:.2%} |")
    if "piqa" in results:
        print(f"| PIQA | {results['piqa']['base']['accuracy']:.2%} | {results['piqa']['finetuned']['accuracy']:.2%} |")

    print("\n" + "="*60)

if __name__ == "__main__":
    main()
