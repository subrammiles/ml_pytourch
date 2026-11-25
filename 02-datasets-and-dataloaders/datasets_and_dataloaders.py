"""Dataset and DataLoader: feed data to a model in shuffled mini-batches.

Dataset:    knows how many samples there are (__len__) and how to get one (__getitem__)
DataLoader: groups samples into batches, shuffles each epoch, can load in parallel
"""
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split


# 1) A custom Dataset: house sizes -> prices, with a transform applied per sample
class HouseDataset(Dataset):
    def __init__(self, n=100, transform=None):
        g = torch.Generator().manual_seed(0)
        self.sizes = torch.rand(n, 1, generator=g) * 200 + 50              # 50-250 m^2
        self.prices = self.sizes * 3 + torch.randn(n, 1, generator=g) * 20  # thousands
        self.transform = transform

    def __len__(self):
        return len(self.sizes)

    def __getitem__(self, idx):
        x, y = self.sizes[idx], self.prices[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


def scale(x):
    return (x - 150) / 60  # rough standardization, applied when a sample is read


ds = HouseDataset(transform=scale)
print("Dataset length:", len(ds))
print("One sample (scaled size, price):", ds[0])

# 2) DataLoader: batches + shuffling
loader = DataLoader(ds, batch_size=16, shuffle=True)
xb, yb = next(iter(loader))
print("\nOne batch shapes:", xb.shape, yb.shape)   # (16, 1) each
print("Batches per epoch:", len(loader), "(100 samples / 16, last batch smaller)")
for i, (xb, yb) in enumerate(loader):
    print(f"  batch {i}: {len(xb)} samples")

# 3) Train / validation split
train_ds, val_ds = random_split(ds, [80, 20], generator=torch.Generator().manual_seed(42))
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)   # shuffle for training
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)      # no need to shuffle
print(f"\nTrain: {len(train_ds)} samples, Validation: {len(val_ds)} samples")

# 4) TensorDataset: quick Dataset when the data is already in tensors
features = torch.randn(10, 3)
labels = torch.randint(0, 2, (10,))
quick = DataLoader(TensorDataset(features, labels), batch_size=4)
print("TensorDataset batch:", [t.shape for t in next(iter(quick))])

# 5) Custom collate_fn: combine samples of DIFFERENT lengths (e.g. sentences)
sentences = [torch.tensor([5, 2, 9]), torch.tensor([7, 1]), torch.tensor([3, 3, 3, 3])]


def pad_batch(batch):
    lengths = torch.tensor([len(s) for s in batch])
    padded = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=0)
    return padded, lengths


padded, lengths = next(iter(DataLoader(sentences, batch_size=3, collate_fn=pad_batch)))
print("\nPadded batch:\n", padded, "\nlengths:", lengths)

# Speed options for big datasets: num_workers=4 (load in parallel processes),
# pin_memory=True (faster copies to a GPU). For images, torchvision.datasets
# and torchvision.transforms provide ready-made datasets and transforms (see 05).
