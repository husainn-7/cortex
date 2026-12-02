import csv
import json
import math
import time

from pathlib import Path

import torch
import matplotlib.pyplot as plt

from generate import load_model, generate_text
from prepare_data import load_dataset, get_batch


RESULTS = Path("results")
RESULTS.mkdir(exist_ok=True)


@torch.no_grad()
def evaluate_model(model, config, data, batches=100):

    losses = []
    correct = 0
    total = 0

    model.eval()

    torch.manual_seed(2026)

    start = time.perf_counter()

    for _ in range(batches):

        x, y = get_batch(data, config)

        logits, loss = model(x, y)

        predictions = logits.argmax(dim=-1)

        correct += (predictions == y).sum().item()
        total += y.numel()

        losses.append(loss.item())

    elapsed = time.perf_counter() - start

    average_loss = sum(losses) / len(losses)

    return {
        "validation_loss": average_loss,
        "perplexity": math.exp(average_loss),
        "next_token_accuracy": correct / total,
        "evaluated_token_positions": total,
        "evaluation_seconds": elapsed
    }


def plot_training():

    with open(
        RESULTS / "training_history.csv",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    steps = [int(r["step"]) for r in rows]

    train_loss = [
        float(r["train_loss"]) for r in rows
    ]

    val_loss = [
        float(r["validation_loss"]) for r in rows
    ]

    perplexity = [
        float(r["perplexity"]) for r in rows
    ]

    plt.style.use("dark_background")

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        steps,
        train_loss,
        color="#c5a36a",
        linewidth=2,
        label="Training loss"
    )

    ax.plot(
        steps,
        val_loss,
        color="#66b3ff",
        linewidth=2,
        label="Validation loss"
    )

    ax.set_title("CORTEX | Learning Curves")
    ax.set_xlabel("Optimization Steps")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "learning_curves.png",
        dpi=200
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.plot(
        steps,
        perplexity,
        color="#c5a36a",
        linewidth=2.5
    )

    ax.set_title("CORTEX | Validation Perplexity")
    ax.set_xlabel("Optimization Steps")
    ax.set_ylabel("Perplexity")
    ax.grid(alpha=0.15)

    fig.tight_layout()

    fig.savefig(
        RESULTS / "perplexity.png",
        dpi=200
    )

    plt.close(fig)


def generation_experiments(model, tokenizer):

    experiments = []

    for temperature in [0.3, 0.8, 1.2]:

        torch.manual_seed(42)

        prompt = "KING:"

        start = time.perf_counter()

        text = generate_text(
            model,
            tokenizer,
            prompt,
            length=500,
            temperature=temperature
        )

        elapsed = time.perf_counter() - start

        generated = text[len(prompt):]

        words = generated.split()

        diversity = (
            len(set(words)) / len(words)
            if words else 0
        )

        experiments.append({
            "temperature": temperature,
            "generation_seconds": elapsed,
            "characters_per_second": 500 / elapsed,
            "unique_word_ratio": diversity,
            "generated_text": text
        })

    return experiments


def main():

    model, tokenizer, checkpoint = load_model(
        "checkpoints/cortex.pt"
    )

    config = model.config

    dataset_tokenizer, _, validation = load_dataset(
        config
    )

    if dataset_tokenizer.characters != tokenizer.characters:
        raise ValueError("Checkpoint vocabulary mismatch.")

    print("=" * 60)
    print("CORTEX | MODEL EVALUATION")
    print("=" * 60)

    metrics = evaluate_model(
        model,
        config,
        validation
    )

    metrics["parameters"] = model.count_parameters()
    metrics["checkpoint_step"] = checkpoint["step"]

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    experiments = generation_experiments(
        model,
        tokenizer
    )

    print("\nGENERATION BENCHMARK")

    for experiment in experiments:

        print(
            f"Temperature: {experiment['temperature']} | "
            f"Speed: "
            f"{experiment['characters_per_second']:.2f} char/s | "
            f"Diversity: "
            f"{experiment['unique_word_ratio']:.4f}"
        )

    report = {
        "model": "CORTEX",
        "metrics": metrics,
        "generation_experiments": experiments
    }

    with open(
        RESULTS / "evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    plot_training()

    print("\nGenerated artifacts:")
    print("results/evaluation.json")
    print("results/learning_curves.png")
    print("results/perplexity.png")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()