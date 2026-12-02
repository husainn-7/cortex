import torch

from config import CortexConfig
from core.model import CortexLM
from prepare_data import load_dataset, get_batch


config = CortexConfig()

torch.manual_seed(config.seed)
torch.set_num_threads(config.cpu_threads)

tokenizer, train_data, val_data = load_dataset(config)

model = CortexLM(
    len(tokenizer),
    config
).to(config.device)

x, y = get_batch(train_data, config)

logits, loss = model(x, y)

print("=" * 55)
print("CORTEX | ARCHITECTURE VERIFICATION")
print("=" * 55)

print("Device:", config.device)
print("Vocabulary:", len(tokenizer))
print("Context length:", config.context_length)
print("Embedding dimension:", config.embedding_dim)
print("Attention heads:", config.num_heads)
print("Transformer layers:", config.num_layers)

print("\nTrainable parameters:", f"{model.count_parameters():,}")

print("Input shape:", x.shape)
print("Output shape:", logits.shape)
print("Initial loss:", round(loss.item(), 4))

loss.backward()

print("\nBackward propagation: SUCCESS")

print("\nUntrained model generation:")

prompt = torch.tensor(
    [tokenizer.encode("KING:")],
    dtype=torch.long
).to(config.device)

generated = model.generate(
    prompt,
    max_new_tokens=100,
    temperature=0.8
)

print(tokenizer.decode(generated[0].tolist()))

print("\nArchitecture verification complete.")