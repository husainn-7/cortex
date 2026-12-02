from dataclasses import dataclass


@dataclass
class CortexConfig:

    # Model architecture
    context_length: int = 128
    embedding_dim: int = 64
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.1

    # Training configuration
    batch_size: int = 16
    learning_rate: float = 3e-4
    max_steps: int = 1000
    eval_interval: int = 100
    eval_batches: int = 20

    # Reproducibility
    seed: int = 42
    device: str = "cpu"
    cpu_threads: int = 4

    # File paths
    dataset_path: str = "data/corpus.txt"
    checkpoint_path: str = "checkpoints/cortex.pt"
    results_path: str = "results"