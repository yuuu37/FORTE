from typing import Optional

import torch
import torch.nn.functional as F


def _normalize(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "none" or mode is None:
        return x
    if mode == "l2":
        return F.normalize(x, dim=-1)
    if mode == "layernorm":
        return F.layer_norm(x, x.shape[-1:])
    raise ValueError("unsupported feature_norm {}".format(mode))


def feature_kd_loss(student_proj: torch.Tensor, teacher_feat: torch.Tensor,
                    loss_type: str = "smooth_l1", feature_norm: str = "layernorm",
                    available: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Return per-sample feature KD loss [B]."""

    student_proj = _normalize(student_proj.float(), feature_norm)
    teacher_feat = _normalize(teacher_feat.detach().float(), feature_norm)

    if loss_type == "smooth_l1":
        loss = F.smooth_l1_loss(student_proj, teacher_feat, reduction="none").mean(dim=-1)
    elif loss_type == "mse":
        loss = F.mse_loss(student_proj, teacher_feat, reduction="none").mean(dim=-1)
    elif loss_type == "cosine":
        loss = 1.0 - F.cosine_similarity(student_proj, teacher_feat, dim=-1)
    else:
        raise ValueError("unsupported kd loss type {}".format(loss_type))

    if available is not None:
        loss = loss * available.float()
    return loss
