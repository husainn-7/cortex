import math

import pytest
import torch

from config import CortexConfig
from core.tokenizer import CharacterTokenizer
from core.attention import CausalSelfAttention
from core.transformer import TransformerBlock
from core.model import CortexLM
from prepare_data import get_batch


@pytest.fixture
def config():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    return CortexConfig(
        context_length=16,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        dropout=0.0,
        batch_size=4,
        device="cpu"
    )


@pytest.fixture
def model(config):

    return CortexLM(65, config)


# ================= TOKENIZER =================


def test_tokenizer_roundtrip():

    text = "CORTEX LANGUAGE MODEL"

    tokenizer = CharacterTokenizer(text)

    assert tokenizer.decode(
        tokenizer.encode(text)
    ) == text


def test_vocabulary_size():

    tokenizer = CharacterTokenizer("AABBCC")

    assert len(tokenizer) == 3


def test_empty_tokenizer():

    with pytest.raises(ValueError):

        CharacterTokenizer("")


def test_unknown_character():

    tokenizer = CharacterTokenizer("ABC")

    with pytest.raises(KeyError):

        tokenizer.encode("Z")


# ================= ATTENTION =================


def test_attention_shape(config):

    attention = CausalSelfAttention(config)

    x = torch.randn(4, 16, 32)

    output = attention(x)

    assert output.shape == x.shape


def test_causal_mask(config):

    attention = CausalSelfAttention(config)

    attention.eval()

    x = torch.randn(1, 16, 32)

    modified = x.clone()

    modified[:, 8:, :] += 100.0

    with torch.no_grad():

        original_output = attention(x)

        modified_output = attention(modified)

    assert torch.allclose(
        original_output[:, :8, :],
        modified_output[:, :8, :],
        atol=1e-5
    )


def test_invalid_attention_dimensions():

    config = CortexConfig(
        embedding_dim=31,
        num_heads=4
    )

    with pytest.raises(ValueError):

        CausalSelfAttention(config)


def test_attention_finite_output(config):

    attention = CausalSelfAttention(config)

    output = attention(
        torch.randn(2, 16, 32)
    )

    assert torch.isfinite(output).all()


# ================= TRANSFORMER =================


def test_transformer_block_shape(config):

    block = TransformerBlock(config)

    x = torch.randn(4, 16, 32)

    output = block(x)

    assert output.shape == x.shape


# ================= LANGUAGE MODEL =================


def test_model_output_shape(model):

    tokens = torch.randint(
        0, 65, (4, 16)
    )

    logits, loss = model(tokens)

    assert logits.shape == (4, 16, 65)

    assert loss is None


def test_model_loss(model):

    x = torch.randint(0, 65, (4, 16))

    y = torch.randint(0, 65, (4, 16))

    _, loss = model(x, y)

    assert torch.isfinite(loss)

    assert loss.item() > 0


def test_gradient_propagation(model):

    x = torch.randint(0, 65, (4, 16))

    y = torch.randint(0, 65, (4, 16))

    _, loss = model(x, y)

    loss.backward()

    for parameter in model.parameters():

        if parameter.requires_grad:

            assert parameter.grad is not None

            assert torch.isfinite(
                parameter.grad
            ).all()


def test_context_length_limit(model):

    tokens = torch.randint(
        0, 65, (1, 17)
    )

    with pytest.raises(ValueError):

        model(tokens)


def test_parameter_count(model):

    expected = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert model.count_parameters() == expected


def test_model_causality(model):

    model.eval()

    x = torch.randint(0, 65, (1, 16))

    modified = x.clone()

    modified[:, 8:] = (
        modified[:, 8:] + 1
    ) % 65

    with torch.no_grad():

        a, _ = model(x)

        b, _ = model(modified)

    assert torch.allclose(
        a[:, :8, :],
        b[:, :8, :],
        atol=1e-5
    )


# ================= GENERATION =================


def test_generation_length(model):

    prompt = torch.tensor([[1, 2, 3]])

    output = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert output.shape == (1, 13)


def test_generation_preserves_prompt(model):

    prompt = torch.tensor([[1, 2, 3]])

    output = model.generate(
        prompt,
        max_new_tokens=10
    )

    assert torch.equal(
        output[:, :3],
        prompt
    )


def test_generated_token_range(model):

    prompt = torch.tensor([[1, 2, 3]])

    output = model.generate(
        prompt,
        max_new_tokens=20
    )

    assert output.min() >= 0

    assert output.max() < 65


def test_invalid_temperature(model):

    with pytest.raises(ValueError):

        model.generate(
            torch.tensor([[1]]),
            temperature=0
        )


def test_generation_restores_training_mode(model):

    model.train()

    model.generate(
        torch.tensor([[1]]),
        max_new_tokens=2
    )

    assert model.training


# ================= DATA PIPELINE =================


def test_batch_dimensions(config):

    data = torch.arange(100)

    x, y = get_batch(data, config)

    assert x.shape == (4, 16)

    assert y.shape == (4, 16)


def test_shifted_targets(config):

    data = torch.arange(100)

    x, y = get_batch(data, config)

    assert torch.equal(
        x[:, 1:],
        y[:, :-1]
    )


def test_short_dataset(config):

    data = torch.arange(5)

    with pytest.raises(ValueError):

        get_batch(data, config)


# ================= TRAINING =================


def test_optimizer_updates_parameters(model):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    before = model.token_embedding.weight.detach().clone()

    x = torch.randint(0, 65, (4, 16))

    y = torch.randint(0, 65, (4, 16))

    optimizer.zero_grad()

    _, loss = model(x, y)

    loss.backward()

    optimizer.step()

    after = model.token_embedding.weight.detach()

    assert not torch.equal(before, after)


def test_perplexity_calculation():

    loss = math.log(65)

    perplexity = math.exp(loss)

    assert perplexity == pytest.approx(65)