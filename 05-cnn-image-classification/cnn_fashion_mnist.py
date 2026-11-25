"""Convolutional neural network (CNN) for images, on Fashion-MNIST.

Fashion-MNIST: 28x28 grayscale photos of clothing in 10 classes (downloads ~30 MB once).
Convolution layers slide small filters over the image to detect local patterns
(edges, textures); pooling shrinks the image; later layers combine the patterns.
"""
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
data_dir = Path(__file__).resolve().parents[1] / "data"

# Transforms: PIL image -> tensor in [0, 1] -> normalized; augmentation for training only
train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(),          # augmentation: more variety for free
    transforms.ToTensor(),
    transforms.Normalize((0.286,), (0.353,)),   # dataset mean and std
])
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.286,), (0.353,))])

train_full = datasets.FashionMNIST(data_dir, train=True, download=True, transform=train_tf)
test_full = datasets.FashionMNIST(data_dir, train=False, download=True, transform=test_tf)
classes = train_full.classes
# Use a subset so it trains in a couple of minutes on a CPU (use all 60,000 on a GPU)
train_ds = Subset(train_full, range(12_000))
test_ds = Subset(test_full, range(2_000))
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=256)

image, label = train_full[0]
print("Image tensor shape (channels, height, width):", tuple(image.shape), "| label:", classes[label])


class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),   # (1,28,28) -> (32,28,28)
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                              # -> (32,14,14)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> (64,14,14)
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                              # -> (64,7,7)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # -> 64*7*7 = 3136
            nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = SmallCNN().to(device)
print("Parameters:", sum(p.numel() for p in model.parameters()))

# Check shapes layer by layer with a fake batch
x = torch.zeros(1, 1, 28, 28)
for layer in model.features:
    x = layer(x.to(device))
    if isinstance(layer, (nn.Conv2d, nn.MaxPool2d)):
        print(f"  after {type(layer).__name__:<10} {tuple(x.shape)}")

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


@torch.no_grad()
def accuracy(loader):
    model.eval()
    correct = total = 0
    for xb, yb in loader:
        preds = model(xb.to(device)).argmax(1)
        correct += (preds == yb.to(device)).sum().item()
        total += len(yb)
    return correct / total


for epoch in range(1, 4):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch}: last batch loss {loss.item():.3f}, test accuracy {accuracy(test_loader):.3f}")

# Per-class accuracy: which clothes are confused?
model.eval()
per_class = torch.zeros(10)
counts = torch.zeros(10)
with torch.no_grad():
    for xb, yb in test_loader:
        preds = model(xb.to(device)).argmax(1).cpu()
        for c in range(10):
            mask = yb == c
            per_class[c] += (preds[mask] == c).sum()
            counts[c] += mask.sum()
print("\nPer-class accuracy:")
for c in range(10):
    print(f"  {classes[c]:<12} {per_class[c] / counts[c]:.2f}")
# Shirts are usually hardest: they look like T-shirts, pullovers and coats.
