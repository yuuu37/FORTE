"""Literal manuscript calibration and common-r evidence routing."""
import math
import torch


@torch.no_grad()
def paper_route(g, u, available, ema, *, cmax, eps_c, eps_omega, tau, gamma):
    if min(tau, eps_c, eps_omega, cmax) <= 0 or gamma < 0:
        raise ValueError('Invalid manuscript constants')
    if not bool(torch.isfinite(g).all() and torch.isfinite(u).all() and torch.isfinite(ema).all()):
        raise ValueError('Nonfinite gradient or EMA')
    dtype = g.dtype
    g, u, ema = g.double(), u.double(), ema.double()
    gn, un = g.norm(dim=-1), u.norm(dim=-1)
    denominator = torch.maximum(torch.maximum(un, ema[None]), torch.full_like(un, eps_c))
    c = (gn[:, None] / denominator).clamp(max=cmax) * available
    q = torch.where(gn[:, None] > 0, c*un/gn[:, None].clamp_min(1e-300), torch.zeros_like(un))
    product = gn[:, None]*un
    s = torch.where(product > 0, (g[:, None]*u).sum(-1)/product.clamp_min(1e-300), torch.zeros_like(un)).clamp(-1, 1)
    active = available.bool() & (s > gamma)
    evidence = active*q*s
    logits = (evidence/tau).masked_fill(~active, -torch.inf)
    full = torch.softmax(torch.cat((torch.full_like(logits[:, :1], math.log(eps_omega)), logits), 1), 1)
    omega = full[:, 1:]
    r = (omega*evidence).sum(1)
    pi = r[:, None]*omega
    output = dict(calibration=c, relative_strength=q, compatibility=s, evidence=evidence,
                  omega=omega, paper_r=r, weights=pi, null_weight=1-pi.sum(1), loss_weights=pi*c)
    return {**{k: v.to(dtype) for k, v in output.items()}, 'active_mask': active}
