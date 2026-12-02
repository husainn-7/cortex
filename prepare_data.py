from pathlib import Path

import torch

from config import CortexConfig
from core.tokenizer import CharacterTokenizer


def load_dataset(config):

    text = Path(config.dataset_path).read_text(
        encoding="utf-8"
    )

    tokenizer = CharacterTokenizer(text)

    tokens = torch.tensor(
        tokenizer.encode(text),
        dtype=torch.long
    )

    split = int(0.9 * len(tokens))

    train_data = tokens[:split]
    val_data = tokens[split:]

    return tokenizer, train_data, val_data


def get_batch(data, config):

    if len(data) <= config.context_length:
        raise ValueError(
            "Dataset is shorter than context length."
        )

    indices = torch.randint(
        0,
        len(data) - config.context_length,
        (config.batch_size,)
    )

    x = torch.stack([
        data[i:i + config.context_length]
        for i in indices
    ])

    y = torch.stack([
        data[i + 1:i + config.context_length + 1]
        for i in indices
    ])

    return x.to(config.device), y.to(config.device)


if __name__ == "__main__":

    config = CortexConfig()

    torch.manual_seed(config.seed)

    tokenizer, train_data, val_data = load_dataset(config)

    print("=" * 55)
    print("CORTEX | DATASET VERIFICATION")
    print("=" * 55)

    print("Vocabulary size:", len(tokenizer))
    print("Training tokens:", len(train_data))
    print("Validation tokens:", len(val_data))

    x, y = get_batch(train_data, config)

    print("Input batch shape:", x.shape)
    print("Target batch shape:", y.shape)

    print("\nInput sequence:")
    print(tokenizer.decode(x[0].tolist()))

    print("\nTarget sequence:")
    print(tokenizer.decode(y[0].tolist()))

    print("\nDataset preparation successful.")