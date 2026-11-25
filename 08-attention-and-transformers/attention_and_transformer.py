"""Self-attention from scratch, then a small Transformer that learns a task.

Self-attention lets every position in a sequence look at every other position
and decide how much each one matters (attention weights). Transformers stack
attention + feed-forward layers; they power modern language models.

  scores  = Q @ K^T / sqrt(d)     how well each query matches each key
  weights = softmax(scores)       each row sums to 1
  output  = weights @ V           weighted mix of the values
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# 1) Scaled dot-product attention by hand
seq_len, d = 4, 8
x = torch.randn(1, seq_len, d)                       # one sequence of 4 token vectors
W_q, W_k, W_v = (nn.Linear(d, d, bias=False) for _ in range(3))
Q, K, V = W_q(x), W_k(x), W_v(x)

scores = Q @ K.transpose(-2, -1) / math.sqrt(d)      # (1, 4, 4)
weights = scores.softmax(dim=-1)
out = weights @ V
print("Attention weights (row i = how much token i attends to each token):")
print(weights[0].detach().round(decimals=2))

# PyTorch's built-in (fast, memory-efficient) version gives the same result
builtin = F.scaled_dot_product_attention(Q, K, V)
print("Matches F.scaled_dot_product_attention:", torch.allclose(out, builtin, atol=1e-6))

# 2) Causal mask: in language models a token may only look at EARLIER tokens
mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
causal = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
print("\nCausal attention weights (upper triangle is zero):")
print(causal[0].detach().round(decimals=2))

# 3) A tiny Transformer classifier on a task that needs looking across the sequence:
#    sequences of digits 0-9; label = 1 if the FIRST digit appears again later.
VOCAB, LEN = 10, 12


def make_batch(n):
    seqs = torch.randint(0, VOCAB, (n, LEN))
    labels = (seqs[:, 1:] == seqs[:, :1]).any(dim=1).long()
    return seqs, labels


class TinyTransformer(nn.Module):
    def __init__(self, d_model=32, heads=4, layers=2):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, d_model)              # token id -> vector
        self.pos = nn.Parameter(torch.randn(1, LEN, d_model) * 0.02)  # learned positions
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=64,
                                           dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Linear(d_model, 2)

    def forward(self, seqs):
        h = self.encoder(self.embed(seqs) + self.pos)          # attention needs position info
        return self.head(h[:, 0])                              # classify from the first position


model = TinyTransformer()
print(f"\nTinyTransformer parameters: {sum(p.numel() for p in model.parameters()):,}")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
test_x, test_y = make_batch(2_000)
print(f"Share of positive examples: {test_y.float().mean():.2f}")

for step in range(1, 1_501):
    model.train()
    xb, yb = make_batch(128)
    loss = F.cross_entropy(model(xb), yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 300 == 0:
        model.eval()
        with torch.no_grad():
            acc = (model(test_x).argmax(1) == test_y).float().mean().item()
        print(f"step {step}: loss {loss.item():.3f}, test accuracy {acc:.3f}")

# To answer, position 0 must compare itself with every other position: exactly
# what self-attention does in one step. Multi-head attention runs several
# attentions in parallel so different heads can look for different things.
# Language models (GPT) = token embeddings + positions + causal attention layers,
# trained to predict the next token.
