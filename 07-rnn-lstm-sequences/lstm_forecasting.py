"""Recurrent networks (LSTM) for sequences: forecast the next value of a time series.

An RNN reads a sequence step by step and keeps a hidden state (a memory of
what it has seen). An LSTM adds gates that decide what to remember and forget,
so it handles longer sequences than a plain RNN.
Task: given the last 30 values of a noisy seasonal signal, predict the next one.
"""
import torch
import torch.nn as nn

torch.manual_seed(0)

# Data: two overlapping cycles + noise (think daily sales with weekly and monthly patterns)
t = torch.arange(0, 1_500, dtype=torch.float32)
series = torch.sin(2 * torch.pi * t / 50) + 0.5 * torch.sin(2 * torch.pi * t / 13) + 0.1 * torch.randn(len(t))

window = 30


def make_windows(s):
    xs = torch.stack([s[i:i + window] for i in range(len(s) - window)])
    ys = s[window:]
    return xs.unsqueeze(-1), ys.unsqueeze(-1)   # (samples, time steps, features=1), (samples, 1)


# Split by TIME, not randomly: train on the past, test on the future
split = 1_200
X_train, y_train = make_windows(series[:split])
X_test, y_test = make_windows(series[split - window:])
print("Input shape (batch, sequence length, features):", tuple(X_train.shape))


class LSTMForecaster(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        outputs, (h_n, c_n) = self.lstm(x)   # outputs: hidden state at every time step
        return self.head(outputs[:, -1])     # use the LAST step's state to predict


model = LSTMForecaster()
out, (h, c) = model.lstm(X_train[:4])
print("LSTM outputs:", tuple(out.shape), "| final hidden state:", tuple(h.shape))

loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
for epoch in range(1, 41):
    model.train()
    perm = torch.randperm(len(X_train))
    for i in range(0, len(X_train), 64):
        idx = perm[i:i + 64]
        loss = loss_fn(model(X_train[idx]), y_train[idx])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # prevents exploding gradients in RNNs
        optimizer.step()
    if epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            print(f"epoch {epoch}: test MSE {loss_fn(model(X_test), y_test).item():.4f}")

# Compare with simple baselines: always worth doing for time series
with torch.no_grad():
    lstm_mse = loss_fn(model(X_test), y_test).item()
naive_mse = loss_fn(X_test[:, -1], y_test).item()          # "tomorrow = today"
mean_mse = loss_fn(X_test.mean(dim=1), y_test).item()      # "tomorrow = average of window"
print(f"\nTest MSE  LSTM: {lstm_mse:.4f} | repeat last value: {naive_mse:.4f} | window mean: {mean_mse:.4f}")
print(f"(The noise alone has MSE about {0.1 ** 2:.4f}: no model can beat that)")

# Multi-step forecast: feed predictions back in, one step at a time
model.eval()
history = series[split - window:split].clone()
preds = []
with torch.no_grad():
    for _ in range(20):
        nxt = model(history[-window:].view(1, window, 1)).item()
        preds.append(nxt)
        history = torch.cat([history, torch.tensor([nxt])])
actual = series[split:split + 20]
print("\n20-step forecast vs actual (first 8):")
for p, a in list(zip(preds, actual.tolist()))[:8]:
    print(f"  predicted {p:+.2f}  actual {a:+.2f}")
print(f"20-step MSE: {((torch.tensor(preds) - actual) ** 2).mean():.4f}")
# The forecast follows the smooth pattern but cannot predict the random noise.
# Over longer horizons, small errors feed back into later inputs, so
# multi-step forecasts usually get less reliable the further ahead they go.

# nn.GRU is a lighter alternative to LSTM. For text, put an nn.Embedding layer
# before the LSTM. Transformers (see 08) have replaced RNNs for most text tasks.
