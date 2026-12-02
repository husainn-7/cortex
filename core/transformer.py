import torch.nn as nn

from core.attention import CausalSelfAttention


class FeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                config.embedding_dim,
                4 * config.embedding_dim
            ),

            nn.GELU(),

            nn.Linear(
                4 * config.embedding_dim,
                config.embedding_dim
            ),

            nn.Dropout(config.dropout)

        )

    def forward(self, x):

        return self.network(x)


class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.attention = CausalSelfAttention(config)

        self.feed_forward = FeedForward(config)

        self.norm1 = nn.LayerNorm(config.embedding_dim)

        self.norm2 = nn.LayerNorm(config.embedding_dim)

    def forward(self, x):

        x = x + self.attention(self.norm1(x))

        x = x + self.feed_forward(self.norm2(x))

        return x