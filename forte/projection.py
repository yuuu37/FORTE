from collections import OrderedDict
from typing import Dict, Optional

import torch.nn as nn


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: Optional[int] = None,
                 dropout: float = 0.0, norm: str = "layernorm"):
        super().__init__()
        layers = []
        if hidden_dim is None or hidden_dim <= 0:
            layers.append(("linear", nn.Linear(in_dim, out_dim)))
        else:
            layers.append(("linear1", nn.Linear(in_dim, hidden_dim)))
            if norm == "layernorm":
                layers.append(("norm1", nn.LayerNorm(hidden_dim)))
            layers.append(("relu", nn.ReLU()))
            if dropout > 0:
                layers.append(("dropout", nn.Dropout(dropout)))
            layers.append(("linear2", nn.Linear(hidden_dim, out_dim)))
        self.net = nn.Sequential(OrderedDict(layers))

    def forward(self, x):
        return self.net(x)


class ProjectionHeadDict(nn.ModuleDict):
    def __init__(self, in_dim: int, teacher_dims: Dict[str, int],
                 hidden_dim: Optional[int] = None, dropout: float = 0.0,
                 norm: str = "layernorm"):
        super().__init__({
            name: ProjectionHead(in_dim, dim, hidden_dim=hidden_dim, dropout=dropout, norm=norm)
            for name, dim in teacher_dims.items()
        })
