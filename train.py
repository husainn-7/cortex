import argparse
import csv
import math
import time

from dataclasses import asdict
from pathlib import Path

import torch

from config import CortexConfig
from core.model import CortexLM
from prepare_data import load_dataset, get_batch


@torch.no_grad()
def estimate_loss(model, train_data, val_data, config):

    results = {}

    was_training = model.training

    model.eval()

    try:

        for name, data in [
            ("train", train_data),
            ("validation", val_data)
        ]:

            losses = []

            for _ in range(config.eval_batches):

                x, y = get_batch(data, config)

                _, loss = model(x, y)

                losses.append(loss.item())

            results[name] = sum(losses) / len(losses)

        return results

    finally:

        model.train(was_training)


def save_checkpoint(
    model,
    optimizer,
    tokenizer,
    config,
    step,
    val_loss
):

    path = Path(config.checkpoint_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save({

        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "config": asdict(config),
        "characters": tokenizer.characters,
        "step": step,
        "validation_loss": val_loss

    }, path)


def train(config):

    torch.manual_seed(config.seed)

    torch.set_num_threads(config.cpu_threads)

    results_dir = Path(config.results_path)

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer, train_data, val_data = load_dataset(config)

    model = CortexLM(
        len(tokenizer),
        config
    ).to(config.device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate
    )

    print("=" * 65)
    print("CORTEX | LANGUAGE MODEL TRAINING")
    print("=" * 65)

    print("Device:", config.device)
    print("Parameters:", f"{model.count_parameters():,}")
    print("Training tokens:", f"{len(train_data):,}")
    print("Validation tokens:", f"{len(val_data):,}")
    print("Training steps:", config.max_steps)
    print("Batch size:", config.batch_size)
    print("Learning rate:", config.learning_rate)

    print("=" * 65)

    history = []

    best_val_loss = float("inf")

    start_time = time.perf_counter()

    model.train()

    for step in range(config.max_steps + 1):

        if (
            step % config.eval_interval == 0
            or step == config.max_steps
        ):

            losses = estimate_loss(
                model,
                train_data,
                val_data,
                config
            )

            elapsed = time.perf_counter() - start_time

            perplexity = math.exp(
                losses["validation"]
            )

            history.append({

                "step": step,
                "train_loss": losses["train"],
                "validation_loss": losses["validation"],
                "perplexity": perplexity,
                "elapsed_seconds": elapsed

            })

            print(
                f"Step {step:5d} | "
                f"Train: {losses['train']:.4f} | "
                f"Val: {losses['validation']:.4f} | "
                f"PPL: {perplexity:.2f} | "
                f"Time: {elapsed:.1f}s",
                flush=True
            )

            if losses["validation"] < best_val_loss:

                best_val_loss = losses["validation"]

                save_checkpoint(
                    model,
                    optimizer,
                    tokenizer,
                    config,
                    step,
                    best_val_loss
                )

                print("  Best checkpoint saved.")

            with open(
                results_dir / "training_history.csv",
                "w",
                newline=""
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=history[0].keys()
                )

                writer.writeheader()
                writer.writerows(history)

        if step == config.max_steps:
            break

        x, y = get_batch(
            train_data,
            config
        )

        _, loss = model(x, y)

        optimizer.zero_grad(
            set_to_none=True
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)
    print("TRAINING COMPLETE")
    print("=" * 65)

    print(f"Best validation loss: {best_val_loss:.4f}")

    print(
        f"Best validation perplexity: "
        f"{math.exp(best_val_loss):.2f}"
    )

    print(f"Total training time: {elapsed:.2f} seconds")
    print("Checkpoint:", config.checkpoint_path)
    print("History:", results_dir / "training_history.csv")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the CORTEX language model."
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=100
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4
    )

    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.eval_interval) <= 0:
        parser.error("Steps, batch size and interval must be positive.")

    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")

    config = CortexConfig(

        max_steps=args.steps,

        batch_size=args.batch_size,

        eval_interval=args.eval_interval,

        learning_rate=args.learning_rate

    )

    train(config)