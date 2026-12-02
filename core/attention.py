import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        if config.embedding_dim % config.num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads

        self.query = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.key = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.value = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=False
        )

        self.projection = nn.Linear(
            config.embedding_dim,
            config.embedding_dim
        )

        self.dropout = nn.Dropout(config.dropout)

        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    config.context_length,
                    config.context_length,
                    dtype=torch.bool
                )
            )
        )

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        q = q.reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.reshape(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        scores = scores.masked_fill(
            ~self.causal_mask[:T, :T],
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        weights = self.dropout(weights)

        output = weights @ v

        output = output.transpose(1, 2).contiguous()

        output = output.reshape(B, T, C)

        return self.dropout(
            self.projection(output)
        )