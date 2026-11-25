# PyTorch

What Is PyTorch?

PyTorch is a deep learning framework used for:

- Neural networks
- Computer vision
- NLP
- Reinforcement learning
- Research & production ML

This repository has runnable examples from tensors to Transformers. Every script prints its results and explains them in comments, and all of them run on a laptop CPU (a GPU is used automatically when available).

## Setup

```bash
# CPU-only build (smaller download); see pytorch.org for the GPU command
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Run a script from the repository root, for example:

```bash
python 04-training-and-evaluation/training_loop.py
```

Lessons 05 and 06 download Fashion-MNIST (~30 MB) into `data/` the first time (git-ignored); lesson 06 also downloads ResNet-18 weights (~45 MB).

## Learning path

### 01-intro — tensors and autograd

- `tensor/tensor.py` — creating tensors.
- `tensor-operations/operation.py` — basic arithmetic.
- `tensor-operations/shapes_and_indexing.py` — shape, dtype, device, indexing, reshape/view, broadcasting, `@`, reductions, NumPy interop.
- `autograd/autograd.py` — a first gradient (dy/dx = 7).
- `autograd/autograd_deeper.py` — gradients of many parameters, accumulation and `zero_grad`, manual gradient descent, `no_grad`, `detach`.
- `simple-neural-network/simple.py`, `fullexample.py` — one linear layer learning y = 2x + 1.

### 02 – 04 — the core workflow

- `02-datasets-and-dataloaders/` — custom `Dataset`, `DataLoader` batching and shuffling, train/validation split, padding variable-length data.
- `03-building-models-nn-module/` — custom `nn.Module`, parameters, activations, `train()` vs `eval()`, `state_dict`, freezing layers.
- `04-training-and-evaluation/` — the full training loop: validation each epoch, AdamW, learning-rate scheduler, early stopping, saving and loading the best checkpoint.

### 05 – 08 — architectures

- `05-cnn-image-classification/` — a CNN on Fashion-MNIST: convolutions, pooling, batch norm, data augmentation, per-class accuracy (~88% in about a minute).
- `06-transfer-learning/` — pretrained ResNet-18: feature extraction vs. fine-tuning vs. training from scratch.
- `07-rnn-lstm-sequences/` — LSTM time-series forecasting, time-based split, gradient clipping, baselines, multi-step forecasts.
- `08-attention-and-transformers/` — self-attention by hand, causal masks, and a small Transformer that learns a task.

## The training loop in five lines

Every PyTorch training loop repeats the same steps for each batch:

```python
logits = model(xb)            # 1. forward
loss = loss_fn(logits, yb)    # 2. loss
optimizer.zero_grad()         # 3. clear old gradients
loss.backward()               # 4. compute new gradients
optimizer.step()              # 5. update the weights
```

Wrap evaluation in `model.eval()` and `torch.no_grad()`, and switch back with `model.train()`.
