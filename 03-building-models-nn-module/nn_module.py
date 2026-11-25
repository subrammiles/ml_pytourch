"""Build models with nn.Module: layers, activations, parameters, and state_dict.

Subclass nn.Module, create layers in __init__, describe the computation in
forward(). PyTorch tracks every parameter of every layer automatically.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1) A custom model: a multi-layer perceptron (MLP) for 3-class classification
class MLP(nn.Module):
    def __init__(self, n_inputs, n_hidden, n_classes, dropout=0.2):
        super().__init__()
        self.hidden1 = nn.Linear(n_inputs, n_hidden)
        self.hidden2 = nn.Linear(n_hidden, n_hidden)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(n_hidden, n_classes)

    def forward(self, x):
        x = F.relu(self.hidden1(x))       # activation adds non-linearity
        x = self.dropout(F.relu(self.hidden2(x)))
        return self.output(x)             # raw scores ("logits"), no softmax here


model = MLP(n_inputs=4, n_hidden=16, n_classes=3)
print(model)

# 2) Parameters
total = sum(p.numel() for p in model.parameters())
print("\nTotal parameters:", total)
for name, p in model.named_parameters():
    print(f"  {name:<16} {tuple(p.shape)}")

# 3) Forward pass on a batch: input (batch, features) -> output (batch, classes)
x = torch.randn(5, 4)
logits = model(x)                          # calls forward()
probs = logits.softmax(dim=1)              # probabilities for humans
print("\nLogits shape:", logits.shape)
print("Probabilities (each row sums to 1):\n", probs.detach().round(decimals=3))
print("Predicted classes:", probs.argmax(dim=1))

# 4) nn.Sequential: quick models without writing a class
seq_model = nn.Sequential(
    nn.Linear(4, 16), nn.ReLU(),
    nn.Linear(16, 16), nn.ReLU(),
    nn.Linear(16, 3),
)
print("\nSequential output shape:", seq_model(x).shape)

# 5) Common layers and activations
print("\nActivations on [-2, -0.5, 0, 0.5, 2]:")
v = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
for name, fn in [("relu", F.relu), ("sigmoid", torch.sigmoid), ("tanh", torch.tanh), ("gelu", F.gelu)]:
    print(f"  {name:<8} {[round(val, 2) for val in fn(v).tolist()]}")
norm = nn.BatchNorm1d(4)
print("BatchNorm output mean per feature (~0):", norm(torch.randn(32, 4) * 5 + 3).mean(dim=0).detach().round(decimals=2))

# 6) train() vs eval(): dropout and batch norm behave differently
model.train()
a, b = model(x), model(x)
print("\ntrain mode, same input twice -> same output?", torch.allclose(a, b))   # dropout is random
model.eval()
a, b = model(x), model(x)
print("eval mode,  same input twice -> same output?", torch.allclose(a, b))

# 7) state_dict: all weights as a dict (what you save to disk)
state = model.state_dict()
print("\nstate_dict keys:", list(state.keys()))
clone = MLP(4, 16, 3)
clone.load_state_dict(state)
clone.eval()
print("Clone gives identical outputs:", torch.allclose(clone(x), model(x)))

# 8) Freezing layers: stop training some parameters (used in transfer learning)
for p in model.hidden1.parameters():
    p.requires_grad = False
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable after freezing hidden1: {trainable} of {total}")
