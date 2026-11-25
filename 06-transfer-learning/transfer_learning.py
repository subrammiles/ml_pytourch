"""Transfer learning: reuse a network pretrained on ImageNet for a new task.

A ResNet-18 trained on 1.2 million photos already detects edges, textures and
shapes. We keep that "backbone" and replace the final layer with one for our
10 classes. Three ways to train, compared on only 1,000 labelled images:
  1. feature extraction: freeze the backbone, train only the new layer
  2. fine-tuning: also train the last block, with a SMALL learning rate
  3. from scratch: random weights, train everything
Downloads: ResNet-18 weights (~45 MB) and Fashion-MNIST (~30 MB, shared with 05).
"""
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
data_dir = Path(__file__).resolve().parents[1] / "data"

# Pretrained models expect what they were trained on: 3-channel images,
# normalized with ImageNet statistics. Grayscale -> 3 channels, upscale to 64x64.
weights = models.ResNet18_Weights.DEFAULT
tf = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize(64),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
train_full = datasets.FashionMNIST(data_dir, train=True, download=True, transform=tf)
test_full = datasets.FashionMNIST(data_dir, train=False, download=True, transform=tf)
# Small labelled set on purpose: transfer learning shines when data is scarce
train_loader = DataLoader(Subset(train_full, range(1_000)), batch_size=32, shuffle=True)
test_loader = DataLoader(Subset(test_full, range(1_000)), batch_size=128)


def build(mode):
    torch.manual_seed(0)
    model = models.resnet18(weights=None if mode == "scratch" else weights)
    if mode in ("frozen", "fine-tune"):
        for p in model.parameters():      # freeze the whole backbone
            p.requires_grad = False
    if mode == "fine-tune":
        for p in model.layer4.parameters():   # ...then unfreeze the last block
            p.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 10)  # new head, always trainable
    return model.to(device)


@torch.no_grad()
def accuracy(model):
    model.eval()
    correct = total = 0
    for xb, yb in test_loader:
        correct += (model(xb.to(device)).argmax(1) == yb.to(device)).sum().item()
        total += len(yb)
    return correct / total


def train(model, lr, epochs=3):
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"  trainable parameters: {sum(p.numel() for p in params):,} "
          f"of {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.Adam(params, lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print(f"  trained in {time.perf_counter() - start:.0f}s, test accuracy {accuracy(model):.3f}")


print("1. Feature extraction (pretrained, frozen backbone, train new head):")
train(build("frozen"), lr=1e-3)
print("2. Fine-tuning (pretrained, train last block + head, small learning rate):")
train(build("fine-tune"), lr=1e-4)
print("3. From scratch (random weights, train everything):")
train(build("scratch"), lr=1e-3)

# What the results show:
#  - Fine-tuning wins: pretrained features + a little adaptation to the new data.
#  - Feature extraction alone is weakest HERE, because small grayscale clothing
#    images look very different from ImageNet photos. It works much better when
#    the new images resemble the pretraining data (photos of objects, animals).
#  - Use a small learning rate when fine-tuning, so the useful pretrained
#    weights are adjusted, not destroyed.
# Other pretrained models: torchvision.models (EfficientNet, ViT, ...),
# timm, and the Hugging Face Hub.
