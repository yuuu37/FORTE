"""Classification training with an external, already aligned batch loader."""
import torch
from torch.nn import functional as F


def supervised_losses(logits, labels):
    """Mean over observed tasks for each molecule; missing labels are -1."""
    if logits.ndim != 2 or logits.shape != labels.shape:
        raise ValueError("Expected logits and labels of shape [batch, tasks]")
    valid = labels != -1
    targets = labels.masked_fill(~valid, 0).to(logits.dtype)
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return losses.masked_fill(~valid, 0).sum(1) / valid.sum(1).clamp_min(1)


def train_epoch(student, predictor, objective, batches, optimizer, *, strength):
    """The optimizer must include student, predictor and projection parameters."""
    student.train()
    predictor.train()
    objective.train()
    total, count = 0., 0
    for graphs, labels, teachers, available in batches:
        optimizer.zero_grad(set_to_none=True)
        h = student(graphs)
        task = supervised_losses(predictor(h), labels)
        loss, _ = objective(h, task, teachers, available, strength=strength)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
    if not count:
        raise ValueError("Empty training loader")
    return total / count
