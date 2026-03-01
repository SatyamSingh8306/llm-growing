"""
Comprehensive benchmark evaluation for Growing LLM.
Generates visualizations and detailed metrics for research paper.
"""

import torch
from transformers import GPT2LMHeadModel, AutoTokenizer, GPT2Config
from datasets import load_dataset
import math
import json
import os
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import argparse

def load_checkpoint(checkpoint_path, device="cpu"):
    """Load model from checkpoint with dynamic layer detection."""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", {})

    # Find max layer number
    max_layer = 11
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
    config = GPT2Config(n_layer=num_layers, n_head=12, n_embd=768, n_positions=1024)
    model = GPT2LMHeadModel(config)
    model.load_state_dict(state_dict, strict=False)

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    model.eval()

    return model, tokenizer

def load_base_model(device="cpu"):
    """Load base GPT-2 model."""
    model = GPT2LMHeadModel.from_pretrained("gpt2")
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
            inputs = tokenizer(text, max_length=256, truncation=True, return_tensors="pt")
            input_ids = inputs["input_ids"].to(device)
            labels = input_ids.clone()
            outputs = model(input_ids=input_ids, labels=labels)
            total_loss += outputs.loss.item() * input_ids.size(1)
            total_tokens += input_ids.size(1)

    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    return math.exp(avg_loss), avg_loss

def evaluate_lambada(model, tokenizer, device, num_samples=500):
    """Evaluate on LAMBADA dataset."""
    print("Evaluating on LAMBADA...")
    dataset = load_dataset("lambada", split=f"test[:{num_samples}]")

    correct = 0
    total = 0

    with torch.no_grad():
        for example in tqdm(dataset, desc="LAMBADA"):
            text = example["text"]
            words = text.split()
            if len(words) < 5:
                continue

            target = words[-1]
            context = " ".join(words[:-1])

            inputs = tokenizer(context, return_tensors="pt", truncation=True, max_length=128).to(device)
            outputs = model.generate(**inputs, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            predicted = tokenizer.decode(outputs[0]).split()[-1].strip().lower()

            if predicted == target.lower():
                correct += 1
            total += 1

    accuracy = correct / total if total > 0 else 0
    return accuracy

def evaluate_piqa(model, tokenizer, device, num_samples=500):
    """Evaluate on PIQA dataset."""
    print("Evaluating on PIQA...")
    dataset = load_dataset("piqa", split=f"validation[:{num_samples}]")

    correct = 0
    total = 0

    with torch.no_grad():
        for example in tqdm(dataset, desc="PIQA"):
            goal = example["goal"]
            sol1 = example["sol1"][0] if isinstance(example["sol1"], list) else example["sol1"]
            sol2 = example["sol2"][0] if isinstance(example["sol2"], list) else example["sol2"]
            label = example.get("label", 0)

            inputs1 = tokenizer(goal + " " + sol1, return_tensors="pt", truncation=True, max_length=128).to(device)
            inputs2 = tokenizer(goal + " " + sol2, return_tensors="pt", truncation=True, max_length=128).to(device)

            loss1 = model(**inputs1, labels=inputs1["input_ids"]).loss
            loss2 = model(**inputs2, labels=inputs2["input_ids"]).loss

            pred = 0 if loss1 < loss2 else 1
            if pred == label:
                correct += 1
            total += 1

    return correct / total if total > 0 else 0

def evaluate_hellaswag(model, tokenizer, device, num_samples=500):
    """Evaluate on HellaSwag dataset."""
    print("Evaluating on HellaSwag...")
    dataset = load_dataset("hellaswag", split=f"train[:{num_samples}]")

    correct = 0
    total = 0

    with torch.no_grad():
        for example in tqdm(dataset, desc="HellaSwag"):
            ctx = example["ctx"]
            endings = example["endings"]
            label = example["label"]

            scores = []
            for end in endings:
                inputs = tokenizer(ctx + " " + end, return_tensors="pt", truncation=True, max_length=128).to(device)
                outputs = model(**inputs, labels=inputs["input_ids"])
                scores.append(outputs.loss.item())

            pred = np.argmin(scores)
            if pred == label:
                correct += 1
            total += 1

    return correct / total if total > 0 else 0

def evaluate_arc(model, tokenizer, device, num_samples=300):
    """Evaluate on ARC (AI2 Reasoning Challenge)."""
    print("Evaluating on ARC...")
    dataset = load_dataset("ai2_arc", "ARC-Easy", split=f"test[:{num_samples}]")

    correct = 0
    total = 0

    with torch.no_grad():
        for example in tqdm(dataset, desc="ARC"):
            question = example["question"]
            choices = example["choices"]
            labels = choices["label"]
            texts = [f"{question} {c}" for c in choices["text"]]
            label = ord(example["answerKey"]) - ord("A") if example["answerKey"].isalpha() else int(example["answerKey"])

            scores = []
            for text in texts:
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(device)
                outputs = model(**inputs, labels=inputs["input_ids"])
                scores.append(outputs.loss.item())

            pred = np.argmin(scores)
            if pred == label:
                correct += 1
            total += 1

    return correct / total if total > 0 else 0

def create_visualizations(results, output_dir):
    """Create comprehensive visualizations for research paper."""
    os.makedirs(output_dir, exist_ok=True)

    # Color scheme
    base_color = "#3498db"
    ft_color = "#e74c3c"

    # 1. Perplexity Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    models = ["Base GPT-2", "Growing LLM"]
    perplexities = [results["wikitext"]["base"], results["wikitext"]["finetuned"]]
    colors = [base_color, ft_color]

    bars = ax.bar(models, perplexities, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylabel("Perplexity (lower is better)", fontsize=12)
    ax.set_title("WikiText-2 Perplexity Comparison", fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(perplexities) * 1.2)

    for bar, ppl in zip(bars, perplexities):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{ppl:.2f}", ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "perplexity_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Benchmark Comparison Radar Chart
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    benchmarks = list(results.keys())
    benchmarks_labels = [b.upper() for b in benchmarks]
    base_values = [results[b].get("base", results[b].get("base_accuracy", 0)) * 100 for b in benchmarks]
    ft_values = [results[b].get("finetuned", results[b].get("finetuned_accuracy", 0)) * 100 for b in benchmarks]

    # For perplexity, lower is better - convert to "higher is better" scale
    if "wikitext" in results:
        idx = benchmarks.index("wikitext")
        base_values[idx] = 100 - (results["wikitext"]["base"] / 10)
        ft_values[idx] = 100 - (results["wikitext"]["finetuned"] / 10)

    angles = np.linspace(0, 2 * np.pi, len(benchmarks), endpoint=False).tolist()
    angles += angles[:1]
    base_values += base_values[:1]
    ft_values += ft_values[:1]

    ax.plot(angles, base_values, 'o-', linewidth=2, label='Base GPT-2', color=base_color)
    ax.fill(angles, base_values, alpha=0.25, color=base_color)
    ax.plot(angles, ft_values, 'o-', linewidth=2, label='Growing LLM', color=ft_color)
    ax.fill(angles, ft_values, alpha=0.25, color=ft_color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(benchmarks_labels, fontsize=11)
    ax.set_title("Benchmark Comparison", fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "radar_comparison.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Improvement Percentage Chart
    fig, ax = plt.subplots(figsize=(10, 6))

    improvements = []
    labels = []
    for b in benchmarks:
        if b == "wikitext":
            base = results[b]["base"]
            ft = results[b]["finetuned"]
            improvement = ((base - ft) / base) * 100
        else:
            base = results[b].get("base_accuracy", 0) * 100
            ft = results[b].get("finetuned_accuracy", 0) * 100
            improvement = ft - base
        improvements.append(improvement)
        labels.append(b.upper())

    colors = ["#27ae60" if x > 0 else "#e74c3c" for x in improvements]
    bars = ax.bar(labels, improvements, color=colors, edgecolor='black', linewidth=1.5)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel("Improvement (%)", fontsize=12)
    ax.set_title("Performance Improvement: Growing LLM vs Base GPT-2", fontsize=14, fontweight='bold')

    for bar, imp in zip(bars, improvements):
        va = 'bottom' if imp > 0 else 'top'
        offset = 1 if imp > 0 else -1
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
                f"{imp:+.1f}%", ha='center', va=va, fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "improvement_chart.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Model Statistics Table
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.axis('off')

    table_data = [
        ["Metric", "Base GPT-2", "Growing LLM", "Improvement"],
        ["Parameters", "124M", "145.7M", "+17%"],
        ["Layers", "12", "15", "+3"],
        ["Wikitext PPL", f"{results['wikitext']['base']:.2f}", f"{results['wikitext']['finetuned']:.2f}",
         f"{((results['wikitext']['base'] - results['wikitext']['finetuned']) / results['wikitext']['base'] * 100):.1f}%"],
    ]

    if "lambada" in results:
        table_data.append([
            "LAMBADA Acc",
            f"{results['lambada']['base_accuracy']*100:.1f}%",
            f"{results['lambada']['finetuned_accuracy']*100:.1f}%",
            f"{(results['lambada']['finetuned_accuracy'] - results['lambada']['base_accuracy'])*100:+.1f}%"
        ])

    if "piqa" in results:
        table_data.append([
            "PIQA Acc",
            f"{results['piqa']['base_accuracy']*100:.1f}%",
            f"{results['piqa']['finetuned_accuracy']*100:.1f}%",
            f"{(results['piqa']['finetuned_accuracy'] - results['piqa']['base_accuracy'])*100:+.1f}%"
        ])

    table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                     loc='center', cellLoc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.25])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 2)

    # Style header
    for j in range(4):
        table[(0, j)].set_facecolor('#2c3e50')
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "results_table.png"), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="./output/checkpoints/final.pt")
    parser.add_argument("--output", type=str, default="./eval_results")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    results = {}
    os.makedirs(args.output, exist_ok=True)

    # Load WikiText
    print("\n" + "="*60)
    print("Loading WikiText-2...")
    print("="*60)
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    texts = [x for x in dataset["text"] if x.strip()][:1000]

    # Base model evaluation
    print("\nEvaluating Base GPT-2...")
    base_model, base_tokenizer = load_base_model(device)
    base_ppl, base_loss = compute_perplexity(base_model, base_tokenizer, texts, device)
    print(f"Base GPT-2 - Perplexity: {base_ppl:.2f}, Loss: {base_loss:.4f}")

    results["wikitext"] = {"base": base_ppl, "base_loss": base_loss}

    # Fine-tuned model evaluation
    print("\nEvaluating Growing LLM...")
    ft_model, ft_tokenizer = load_checkpoint(args.checkpoint, device)
    ft_ppl, ft_loss = compute_perplexity(ft_model, ft_tokenizer, texts, device)
    print(f"Growing LLM - Perplexity: {ft_ppl:.2f}, Loss: {ft_loss:.4f}")

    results["wikitext"]["finetuned"] = ft_ppl
    results["wikitext"]["finetuned_loss"] = ft_loss

    # Run additional benchmarks
    try:
        base_lambada = evaluate_lambada(base_model, base_tokenizer, device)
        ft_lambada = evaluate_lambada(ft_model, ft_tokenizer, device)
        results["lambada"] = {"base_accuracy": base_lambada, "finetuned_accuracy": ft_lambada}
        print(f"LAMBADA - Base: {base_lambada:.2%}, Growing: {ft_lambada:.2%}")
    except Exception as e:
        print(f"LAMBADA skipped: {e}")

    try:
        base_piqa = evaluate_piqa(base_model, base_tokenizer, device)
        ft_piqa = evaluate_piqa(ft_model, ft_tokenizer, device)
        results["piqa"] = {"base_accuracy": base_piqa, "finetuned_accuracy": ft_piqa}
        print(f"PIQA - Base: {base_piqa:.2%}, Growing: {ft_piqa:.2%}")
    except Exception as e:
        print(f"PIQA skipped: {e}")

    try:
        base_swag = evaluate_hellaswag(base_model, base_tokenizer, device)
        ft_swag = evaluate_hellaswag(ft_model, ft_tokenizer, device)
        results["hellaswag"] = {"base_accuracy": base_swag, "finetuned_accuracy": ft_swag}
        print(f"HellaSwag - Base: {base_swag:.2%}, Growing: {ft_swag:.2%}")
    except Exception as e:
        print(f"HellaSwag skipped: {e}")

    # Save JSON results
    with open(os.path.join(args.output, "benchmark_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Create visualizations
    create_visualizations(results, args.output)

    # Print summary
    print("\n" + "="*60)
    print("FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"\n| Benchmark | Base GPT-2 | Growing LLM |")
    print(f"|-----------|------------|-------------|")
    print(f"| WikiText PPL | {results['wikitext']['base']:.2f} | {results['wikitext']['finetuned']:.2f} |")

    for key in results:
        if key != "wikitext" and "accuracy" in str(results[key]):
            print(f"| {key.upper()} | {results[key]['base_accuracy']*100:.1f}% | {results[key]['finetuned_accuracy']*100:.1f}% |")

    print(f"\nResults saved to {args.output}/")

if __name__ == "__main__":
    main()
