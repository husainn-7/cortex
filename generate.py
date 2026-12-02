import argparse
from pathlib import Path

import torch

from config import CortexConfig
from core.tokenizer import CharacterTokenizer
from core.model import CortexLM


def load_model(checkpoint_path):

    path = Path(checkpoint_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    config = CortexConfig(
        **checkpoint["config"]
    )

    config.device = "cpu"

    torch.set_num_threads(
        config.cpu_threads
    )

    tokenizer = CharacterTokenizer(
        "".join(checkpoint["characters"])
    )

    model = CortexLM(
        len(tokenizer),
        config
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    return model, tokenizer, checkpoint


def generate_text(
    model,
    tokenizer,
    prompt,
    length,
    temperature
):

    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    unknown = set(prompt) - set(
        tokenizer.characters
    )

    if unknown:
        raise ValueError(
            f"Unsupported characters: {unknown}"
        )

    tokens = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long
    )

    output = model.generate(
        tokens,
        max_new_tokens=length,
        temperature=temperature
    )

    return tokenizer.decode(
        output[0].tolist()
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate text using CORTEX."
    )

    parser.add_argument(
        "--prompt",
        type=str,
        default="KING:"
    )

    parser.add_argument(
        "--length",
        type=int,
        default=500
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/cortex.pt"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    if args.length <= 0:
        parser.error("Length must be positive.")

    if args.temperature <= 0:
        parser.error("Temperature must be positive.")

    torch.manual_seed(args.seed)

    model, tokenizer, checkpoint = load_model(
        args.checkpoint
    )

    print("=" * 65)
    print("CORTEX | LANGUAGE GENERATION ENGINE")
    print("=" * 65)

    print("Parameters:", model.count_parameters())
    print("Checkpoint step:", checkpoint["step"])
    print(
        "Validation loss:",
        round(checkpoint["validation_loss"], 4)
    )

    print("Temperature:", args.temperature)
    print("Prompt:", args.prompt)

    print("=" * 65)

    output = generate_text(
        model,
        tokenizer,
        args.prompt,
        args.length,
        args.temperature
    )

    print("\n" + output)

    print("\n" + "=" * 65)
    print("GENERATION COMPLETE")