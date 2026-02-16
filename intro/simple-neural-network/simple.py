import torch
import torch.nn as nn

model = nn.Linear(in_features=1, out_features=1)

print(model.weight)
print(model.bias)
