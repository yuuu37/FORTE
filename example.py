"""Synthetic CPU example. Dimensions and settings are illustrative."""
import torch
from torch import nn
from torch.nn import functional as F

from forte.objective import RoutedDistillation
from forte.projection import ProjectionHeadDict


def main():
    torch.manual_seed(7)
    dims = {"iem": 8, "edg": 10, "smi": 6}
    encoder = nn.Linear(5, 12)
    classifier = nn.Linear(12, 1)
    heads = ProjectionHeadDict(12, dims, hidden_dim=16)
    objective = RoutedDistillation(heads, momentum=.9, tau=.2, gamma=0., cmax=5.)
    optimizer = torch.optim.Adam(nn.ModuleList([encoder, classifier, objective]).parameters())

    h = encoder(torch.randn(4, 5))
    target = torch.tensor([0., 1., 0., 1.])
    task = F.binary_cross_entropy_with_logits(classifier(h).flatten(), target, reduction="none")
    teachers = {name: torch.randn(4, dim) for name, dim in dims.items()}
    mask = torch.tensor([[1, 1, 1], [1, 0, 1], [1, 1, 0], [0, 0, 0]], dtype=torch.bool)
    optimizer.zero_grad()
    loss, route = objective(h, task, teachers, mask, strength=.5)
    loss.backward()
    optimizer.step()
    print("Synthetic loss:", loss.item())
    print("Teacher mass:", route["weights"].sum(1).tolist())


if __name__ == "__main__":
    main()
