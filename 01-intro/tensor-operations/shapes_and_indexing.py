"""Tensor essentials: shape, dtype, device, indexing, reshaping, broadcasting, matmul.

Most PyTorch bugs are shape bugs. Print .shape often.
"""
import numpy as np
import torch

# Attributes
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
print(x)
print("shape:", x.shape, "| dtype:", x.dtype, "| device:", x.device, "| ndim:", x.ndim)

# Creating tensors
print("\nzeros:", torch.zeros(2, 3).shape, "| ones_like:", torch.ones_like(x).shape)
print("arange:", torch.arange(0, 10, 3), "| linspace:", torch.linspace(0, 1, 5))
torch.manual_seed(0)  # makes random numbers reproducible
print("rand (uniform 0-1):", torch.rand(3))
print("randn (normal):", torch.randn(3))

# Indexing works like NumPy
print("\nRow 1:", x[1])
print("Column 2:", x[:, 2])
print("Last two columns of first two rows:\n", x[:2, -2:])
print("Values > 5:", x[x > 5])

# Reshaping: the total number of elements must stay the same
print("\nview(4, 3):\n", x.view(4, 3))
print("reshape(-1) (flatten):", x.reshape(-1))   # -1 = work out this size
print("unsqueeze(0) adds a dimension:", x.unsqueeze(0).shape)  # (1, 3, 4): a batch of 1
print("squeeze removes size-1 dims:", torch.zeros(1, 3, 1).squeeze().shape)
print("transpose / .T:", x.T.shape)
print("permute (e.g. images HWC -> CHW):", torch.zeros(32, 32, 3).permute(2, 0, 1).shape)

# Joining
print("\ncat along rows:", torch.cat([x, x], dim=0).shape)
print("stack (new dim):", torch.stack([x, x], dim=0).shape)

# Element-wise vs matrix multiplication
a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
print("\nElement-wise a * b:\n", a * b)
print("Matrix product a @ b:\n", a @ b)

# Broadcasting: shapes are matched from the right; size-1 dims stretch
batch = torch.ones(4, 3)          # 4 samples, 3 features
bias = torch.tensor([10.0, 20.0, 30.0])
print("\n(4, 3) + (3,) ->", (batch + bias).shape)

# Reductions along a dimension
scores = torch.tensor([[1.0, 5.0, 2.0], [7.0, 3.0, 4.0]])
print("\nsum over dim=1 (per row):", scores.sum(dim=1))
print("mean over dim=0 (per column):", scores.mean(dim=0))
print("argmax per row (predicted class):", scores.argmax(dim=1))

# dtypes: neural networks use float32; labels for classification use int64 (long)
labels = torch.tensor([0, 2, 1])
print("\nlabels dtype:", labels.dtype, "| as float:", labels.float().dtype)

# NumPy interop: shares memory on CPU
arr = np.array([1.0, 2.0, 3.0])
t = torch.from_numpy(arr)
arr[0] = 100
print("\nfrom_numpy shares memory:", t)
print("back to NumPy:", t.numpy())

# Devices: move tensors (and models) to the GPU when available
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("\nBest device here:", device, "| tensor on it:", torch.ones(2, device=device).device)
# All tensors in one operation must be on the same device.
