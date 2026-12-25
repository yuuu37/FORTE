"""One FORTE loss evaluation at the shared graph embedding."""
import torch
from torch import nn

from .losses import feature_kd_loss
from .routing import paper_route


class RoutedDistillation(nn.Module):
    """Keep one instance per training run. Columns follow the head order."""

    def __init__(self, heads, *, momentum, tau, gamma, cmax, eps_c=1e-8, eps_omega=1e-8):
        super().__init__()
        if not heads or not 0 <= momentum < 1:
            raise ValueError("Expected teacher heads and momentum in [0, 1)")
        self.heads = heads
        self.momentum = momentum
        self.routing = dict(tau=tau, gamma=gamma, cmax=cmax, eps_c=eps_c, eps_omega=eps_omega)
        self.register_buffer("running_norm", torch.zeros(len(heads)))
        self.register_buffer("updates", torch.zeros(len(heads), dtype=torch.long))

    @torch.no_grad()
    def _calibrate(self, gradients, mask):
        counts = mask.sum(0)
        if self.training:
            norms = (gradients.norm(dim=-1) * mask).sum(0) / counts.clamp_min(1)
            updated = self.momentum * self.running_norm + (1 - self.momentum) * norms
            self.running_norm.copy_(torch.where(counts > 0, updated, self.running_norm))
            self.updates.add_(counts > 0)
        correction = 1 - self.momentum ** self.updates.to(self.running_norm.dtype)
        return self.running_norm / correction.clamp_min(torch.finfo(correction.dtype).eps)

    def forward(self, h, task_losses, teachers, available, *, strength):
        """task_losses: [B], teachers: name -> [B,D_k], available: [B,K]."""
        if h.ndim != 2 or task_losses.shape != (len(h),):
            raise ValueError("Provide one supervised loss for each graph embedding")
        if available.shape != (len(h), len(self.heads)) or available.dtype != torch.bool:
            raise ValueError("Expected a boolean [B,K] mask in projection head order")
        losses = []
        for k, (name, head) in enumerate(self.heads.items()):
            present = available[:, k]
            target = teachers[name].detach().masked_fill(~present[:, None], 0)
            projected = head(h)
            if projected.shape != target.shape:
                raise ValueError(f"Teacher shape mismatch: {name}")
            losses.append(feature_kd_loss(projected, target, available=present))

        # Retain the graph for the optimizer, but never differentiate the router.
        def grad(vec):
            return torch.autograd.grad(vec.sum(), h, retain_graph=True)[0].detach()

        g = grad(task_losses)
        u = torch.stack([grad(vec) for vec in losses], dim=1)
        ema = self._calibrate(u, available)
        route = paper_route(g, u, available, ema, **self.routing)
        kd = (torch.stack(losses, dim=1) * route["loss_weights"]).sum(1).mean()
        return task_losses.mean() + strength * kd, route
