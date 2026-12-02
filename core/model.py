import torch
import torch.nn as nn
import torch.nn.functional as F

from core.transformer import TransformerBlock


class CortexLM(nn.Module):

    def __init__(self, vocab_size, config):
        super().__init__()

        self.config = config
        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(
            vocab_size,
            config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(
            config.embedding_dim
        )

        self.lm_head = nn.Linear(
            config.embedding_dim,
            vocab_size
        )

        self.apply(self.initialize_weights)

    @staticmethod
    def initialize_weights(module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, tokens, targets=None):

        B, T = tokens.shape

        if T > self.config.context_length:
            raise ValueError("Context length exceeded.")

        token_embeddings = self.token_embedding(tokens)

        positions = torch.arange(
            T,
            device=tokens.device
        )

        position_embeddings = self.position_embedding(
            positions
        )

        x = token_embeddings + position_embeddings

        x = self.blocks(x)

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        tokens,
        max_new_tokens=200,
        temperature=1.0
    ):

        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        was_training = self.training

        self.eval()

        try:

            for _ in range(max_new_tokens):

                context = tokens[
                    :, -self.config.context_length:
                ]

                logits, _ = self(context)

                logits = logits[:, -1, :] / temperature

                probabilities = F.softmax(
                    logits,
                    dim=-1
                )

                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

                tokens = torch.cat(
                    (tokens, next_token),
                    dim=1
                )

            return tokens

        finally:
            self.train(was_training)

    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )