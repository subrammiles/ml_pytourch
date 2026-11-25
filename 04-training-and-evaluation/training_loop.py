"""A complete, reusable training loop: train/validate each epoch, track metrics,
use a learning-rate scheduler, stop early, and save/load the best checkpoint.

Task: classify points from three interleaving spirals (needs a non-linear model).
"""
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", device)


# Data: 3 spirals, 300 points each
def make_spirals(n_per_class=300, noise=0.2):
    xs, ys = [], []
    for c in range(3):
        r = torch.linspace(0.0, 1, n_per_class)                     # distance from centre
        t = torch.linspace(c * 4, (c + 1) * 4, n_per_class) + torch.randn(n_per_class) * noise  # angle
        xs.append(torch.stack([r * torch.sin(t), r * torch.cos(t)], dim=1))
        ys.append(torch.full((n_per_class,), c))
    return torch.cat(xs), torch.cat(ys)


X, y = make_spirals()
train_ds, val_ds = random_split(TensorDataset(X, y), [720, 180], generator=torch.Generator().manual_seed(0))
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=180)

model = nn.Sequential(
    nn.Linear(2, 64), nn.ReLU(),
    nn.Linear(64, 64), nn.ReLU(),
    nn.Linear(64, 3),
).to(device)

loss_fn = nn.CrossEntropyLoss()     # takes raw logits + integer class labels
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)  # halve LR every 40 epochs


def train_one_epoch():
    model.train()                    # enable dropout / batch-norm updates
    total_loss, correct = 0.0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)           # 1. forward
        loss = loss_fn(logits, yb)   # 2. loss
        optimizer.zero_grad()        # 3. clear old gradients
        loss.backward()              # 4. backpropagate
        optimizer.step()             # 5. update weights
        total_loss += loss.item() * len(xb)
        correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / len(train_ds), correct / len(train_ds)


@torch.no_grad()                     # no gradients needed for evaluation
def evaluate(loader, n):
    model.eval()
    total_loss, correct = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * len(xb)
        correct += (logits.argmax(1) == yb).sum().item()
    return total_loss / n, correct / n


checkpoint = Path(__file__).parent / "best_model.pt"
best_val_loss, patience, bad_epochs = float("inf"), 25, 0

for epoch in range(1, 301):
    train_loss, train_acc = train_one_epoch()
    val_loss, val_acc = evaluate(val_loader, len(val_ds))
    scheduler.step()

    if val_loss < best_val_loss:     # keep the best model seen so far
        best_val_loss, bad_epochs = val_loss, 0
        torch.save({"epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "val_loss": val_loss}, checkpoint)
    else:
        bad_epochs += 1

    if epoch == 1 or epoch % 20 == 0:
        print(f"epoch {epoch:>3} | train loss {train_loss:.3f} acc {train_acc:.2f} | "
              f"val loss {val_loss:.3f} acc {val_acc:.2f} | lr {scheduler.get_last_lr()[0]:.4f}")

    if bad_epochs >= patience:       # early stopping
        print(f"Early stopping at epoch {epoch}: no improvement for {patience} epochs")
        break

# Load the best checkpoint (not necessarily the last epoch)
saved = torch.load(checkpoint, map_location=device)
model.load_state_dict(saved["model"])
val_loss, val_acc = evaluate(val_loader, len(val_ds))
print(f"\nBest checkpoint from epoch {saved['epoch']}: val loss {val_loss:.3f}, val acc {val_acc:.2f}")

# Predict new points
model.eval()
with torch.no_grad():
    new_points = torch.tensor([[0.0, 0.0], [0.5, 0.5], [-0.6, 0.2]], device=device)
    probs = model(new_points).softmax(dim=1)
print("Predicted classes for new points:", probs.argmax(1).tolist())
print("Confidence:", [round(p, 2) for p in probs.max(1).values.tolist()])

checkpoint.unlink()  # clean up the example file
# To resume training later, also restore the optimizer: optimizer.load_state_dict(saved["optimizer"])
