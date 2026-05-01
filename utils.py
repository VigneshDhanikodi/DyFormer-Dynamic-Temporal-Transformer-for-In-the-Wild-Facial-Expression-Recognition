"""
Utilities for DyFormer-FER:
  - DMIN: Dynamic Multi-Instance Normalization (from original M3DFEL)
  - build_scheduler: Cosine LR scheduler
  - AverageMeter: metric tracking helper
"""

import torch
import torch.nn as nn
from einops import rearrange
from timm.scheduler.cosine_lr import CosineLRScheduler


# ─────────────────────────────────────────────────────────────────────────────
#  DMIN  (Dynamic Multi-Instance Normalization)
# ─────────────────────────────────────────────────────────────────────────────

class DMIN(nn.Module):
    """
    Dynamically blends Instance Normalization and Layer Normalization
    using learned scalar weights.  Preserves both local and global
    statistics for robust expression feature normalization.
    """

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight      = nn.Parameter(torch.ones(1, num_features, 1))
        self.bias        = nn.Parameter(torch.zeros(1, num_features, 1))
        self.mean_weight = nn.Parameter(torch.ones(2))
        self.var_weight  = nn.Parameter(torch.ones(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, C]  →  [B, T, C]"""
        x = rearrange(x, 'b c n -> b n c')

        mean_in  = x.mean(-1, keepdim=True)
        var_in   = x.var(-1, keepdim=True)

        mean_ln  = mean_in.mean(1, keepdim=True)
        var_ln   = (var_in + mean_in ** 2).mean(1, keepdim=True) - mean_ln ** 2

        sw_m     = torch.softmax(self.mean_weight, dim=0)
        sw_v     = torch.softmax(self.var_weight,  dim=0)

        mean     = sw_m[0] * mean_in + sw_m[1] * mean_ln
        var      = sw_v[0] * var_in  + sw_v[1] * var_ln

        x        = (x - mean) / (var + self.eps).sqrt()
        x        = x * self.weight + self.bias
        return rearrange(x, 'b n c -> b c n')


# ─────────────────────────────────────────────────────────────────────────────
#  Scheduler
# ─────────────────────────────────────────────────────────────────────────────

def build_scheduler(args, optimizer, n_iter_per_epoch: int):
    """Cosine LR scheduler with linear warm-up."""
    num_steps    = int(args.epochs * n_iter_per_epoch)
    warmup_steps = int(args.warmup_epochs * n_iter_per_epoch)

    return CosineLRScheduler(
        optimizer,
        t_initial=num_steps,
        lr_min=args.min_lr,
        warmup_lr_init=args.warmup_lr,
        warmup_t=warmup_steps,
        cycle_limit=1,
        t_in_epochs=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  AverageMeter
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """Computes and stores the running average of a metric."""

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.avg   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"
