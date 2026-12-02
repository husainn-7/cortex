# CORTEX

### Experimental Decoder-Only Transformer Language Model

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-red)
![Tests](https://img.shields.io/badge/Tests-25%20Passed-brightgreen)
![Parameters](https://img.shields.io/badge/Parameters-116289-gold)
![Architecture](https://img.shields.io/badge/Architecture-Transformer-black)

## Overview

CORTEX is a miniature autoregressive language model implementing a
decoder-only transformer architecture using PyTorch.

The project explores the fundamental mechanisms behind modern
generative language models, including character-level tokenization,
causal multi-head self-attention, learned positional embeddings,
residual connections, feed-forward networks and autoregressive sampling.

The model is trained from randomly initialized weights on the
Tiny Shakespeare corpus using CPU-only computation.

No pretrained language models or external AI APIs are used.

## Architecture

```mermaid
flowchart TD
    A[Input Text] --> B[Character Tokenizer]
    B --> C[Token and Positional Embeddings]
    C --> D[Layer Normalization]
    D --> E[Causal Multi-Head Self-Attention]
    E --> F[Residual Addition]
    C --> F
    F --> G[Layer Normalization]
    G --> H[Feed-Forward Network]
    H --> I[Residual Addition]
    F --> I
    I --> J[Final Layer Normalization]
    J --> K[Linear Output Projection]
    K --> L[Next-Character Prediction]
```

The attention and feed-forward stages form a transformer block,
repeated twice in the experimental model.

## Model Configuration

| Parameter | Value |
|---|---|
| Architecture | Decoder-only transformer |
| Trainable parameters | 116,289 |
| Transformer blocks | 2 |
| Attention heads | 4 |
| Embedding dimension | 64 |
| Feed-forward dimension | 256 |
| Context length | 128 |
| Vocabulary size | 65 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Batch size | 16 |
| Training device | CPU |
| CPU threads | 4 |
| Random seed | 42 |

## Dataset

Tiny Shakespeare, obtained from the karpathy/char-rnn repository.

| Dataset property | Value |
|---|---:|
| Total characters | 1,115,394 |
| Training characters | 1,003,854 |
| Validation characters | 111,540 |
| Unique characters | 65 |
| Training split | 90% |
| Validation split | 10% |

The text corpus is divided chronologically into training and
validation partitions. The character vocabulary is constructed
from the complete corpus.

## Training Results

The primary experiment consists of 5,000 optimization steps
and 10,240,000 sampled training-token presentations.

Total experiment duration: 748.8 seconds on CPU.

| Metric | Initial | Final |
|---|---:|---:|
| Training loss | 4.2094 | 1.8514 |
| Validation loss | 4.2083 | 1.9658 |
| Validation perplexity | 67.24 | 7.14 |

Validation loss decreased by approximately 53.29%, while
validation perplexity decreased by approximately 89.38%.

### Learning Curves

![Learning Curves](results/learning_curves.png)

### Validation Perplexity

![Perplexity](results/perplexity.png)

## Post-Training Evaluation

A separate evaluation pass was conducted using 100 sampled
batches from the existing validation partition.

| Metric | Result |
|---|---:|
| Validation loss | 1.9557 |
| Perplexity | 7.0688 |
| Next-character accuracy | 42.00% |
| Sampled token positions | 204,800 |
| Evaluation duration | 3.5948 seconds |

The sampled token positions may overlap. This evaluation
does not constitute an independent external test set.

## Generation Benchmark

Each experiment generated 500 characters using the prompt
"KING:" and random seed 42.

| Temperature | Characters/sec | Unique-word ratio |
|---|---:|---:|
| 0.3 | 145.91 | 39.47% |
| 0.8 | 173.55 | 79.21% |
| 1.2 | 202.10 | 97.65% |

Low temperatures produced repetitive sequences, while higher
temperatures increased lexical diversity and malformed words.

Temperature 0.8 provided a reasonable qualitative balance
among the observed samples.

These are single-run throughput measurements. Differences
in measured speed do not establish a causal relationship
between temperature and inference performance.

## Generated Text Example

Temperature: 0.8

```text
KING:
What, timstant, for low would I have tour a strue whicke.

CORIANUS:
No, I good.

For reas forther stainstand mutter nemight,
And that not theme a he the how pranty gor'd you lortae:
He lights the and come of the good combe.
```

The model reproduces aspects of Shakespearean dialogue,
punctuation, capitalization and word structure, but does
not consistently generate grammatically coherent language.

## Core Capabilities

- Reversible character-level tokenization
- Custom scaled dot-product self-attention
- Causal attention masking
- Multi-head attention
- Learned positional embeddings
- Pre-normalization transformer blocks
- GELU feed-forward networks
- Residual connections
- Autoregressive text generation
- Temperature-controlled sampling
- AdamW optimization
- Gradient clipping
- Validation-based checkpoint selection
- Quantitative evaluation
- Training visualization
- Automated unit testing

## Project Structure

```text
cortex/
├── core/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── attention.py
│   ├── transformer.py
│   └── model.py
├── data/
├── checkpoints/
├── results/
│   ├── training_history.csv
│   ├── evaluation.json
│   ├── learning_curves.png
│   └── perplexity.png
├── tests/
│   └── test_cortex.py
├── config.py
├── prepare_data.py
├── verify_model.py
├── train.py
├── generate.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/husainn-7/cortex.git
cd cortex

python -m venv .venv
```

Activate the virtual environment on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For CPU-only PyTorch installations:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Dataset Preparation

```bash
mkdir data
curl -L https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/corpus.txt

python prepare_data.py
```

## Architecture Verification

```bash
python verify_model.py
```

## Training

Short experimental run:

```bash
python train.py --steps 100 --batch-size 16 --eval-interval 25
```

Full experimental run:

```bash
python train.py --steps 5000 --batch-size 16 --eval-interval 250
```

## Text Generation

After training:

```bash
python generate.py --prompt "KING:" --length 500 --temperature 0.8
```

## Evaluation

```bash
python evaluate.py
```

## Automated Testing

```bash
python -m pytest tests -v
```

Recorded result:

```text
25 passed in 7.34s
```

Tests cover tokenization, causal masking, attention dimensions,
transformer behaviour, gradient propagation, generation,
dataset batching and optimizer updates.

## Experimental Limitations

- Small character-level vocabulary.
- Limited model capacity and context window.
- Training restricted to a single literary corpus.
- No independent external test dataset.
- Generated text is not reliably grammatically coherent.
- Benchmark measurements are hardware-dependent.
- No instruction tuning or conversational alignment.
- No comparison against larger pretrained language models.

CORTEX is an educational and experimental language-model
implementation, not a production-grade conversational AI.

## Reproducibility

Training configuration, random seeds, evaluation results and
learning curves are documented in the repository.

Model checkpoints and the downloaded corpus are excluded
from Git and can be regenerated using the training pipeline.

Exact results may vary across hardware and software versions.

## Dataset Attribution

Tiny Shakespeare dataset:

https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare

## Author

Hussain Muntaha

Computer Science — Artificial Intelligence

Portfolio: https://husainn-7.github.io/

GitHub: https://github.com/husainn-7
