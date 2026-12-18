"""The MLP. Input = W consecutive sensor rows flattened to W x 14 numbers. Output = remaining life / 125."""
import torch
from torch import nn

from .settings import CAP


class WindowMLP(nn.Module):
    def __init__(self, n_inputs, layers, width, dropout):
        super().__init__()
        parts, size = [], n_inputs
        for _ in range(layers):
            parts += [nn.Linear(size, width), nn.ReLU()]
            if dropout > 0:
                parts.append(nn.Dropout(dropout))  # only active in train mode
            size = width
        parts.append(nn.Linear(size, 1))  # linear output: predictions are not bounded
        self.net = nn.Sequential(*parts)

    def forward(self, x):
        return self.net(x).squeeze(-1)  # scaled units; multiply by CAP for cycles


@torch.no_grad()
def predict_cycles(model, x):
    model.eval()
    return (model(torch.from_numpy(x)) * CAP).numpy().astype("float64")
