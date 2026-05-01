"""
Loss Functions for DyFormer

1. Intensity-Aware Loss (IAL) — from original M3DFEL
2. TemporalConsistencyLoss (TCL) — NEW
     Forces adjacent temporal bag embeddings to be smoothly consistent,
     penalizing abrupt unrealistic expression transitions.
3. PrototypeContrastiveLoss (PCL) — NEW
     Pulls each sample's embedding towards its ground-truth emotion
     prototype and pushes it away from the hardest negative prototype,
     using a margin-based contrastive objective.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class IntensityAwareLoss(nn.Module):
    """
    Original IAL from M3DFEL.
    Focuses gradient on the hardest negative class (excluding GT).
    """

    def __init__(self, num_classes: int = 7, lam: float = 0.1,
                 label_smoothing: float = 0.1):
        super().__init__()
        self.num_classes     = num_classes
        self.lam             = lam
        self.ce              = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B = logits.shape[0]
        target_mask   = F.one_hot(targets, self.num_classes).float()
        masked_logits = logits.clone() + target_mask * -1e9
        _, hard_neg   = torch.max(masked_logits, dim=1)
        neg_mask      = F.one_hot(hard_neg, self.num_classes).float()

        loss_ial = self.ce(
            logits - 1e9 * (1 - target_mask - neg_mask), targets
        )
        loss_ce  = self.ce(logits, targets)
        return loss_ce + self.lam * loss_ial


class TemporalConsistencyLoss(nn.Module):
    """
    NEW — Temporal Consistency Loss (TCL)

    Encourages smooth temporal transitions in the feature sequence by
    penalizing large cosine-distance jumps between consecutive bag features.

    L_TCL = (1/T-1) Σ_t  (1 - cos(f_t, f_{t+1}))
    """

    def __init__(self, weight: float = 0.05):
        super().__init__()
        self.weight = weight

    def forward(self, bag_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bag_features: [B, T, D]  — sequence of instance embeddings
        Returns:
            scalar loss
        """
        f_t  = bag_features[:, :-1, :]   # [B, T-1, D]
        f_t1 = bag_features[:, 1:,  :]   # [B, T-1, D]

        cos_sim = F.cosine_similarity(f_t, f_t1, dim=-1)      # [B, T-1]
        loss    = (1 - cos_sim).mean()
        return self.weight * loss


class PrototypeContrastiveLoss(nn.Module):
    """
    NEW — Prototype Contrastive Loss (PCL)

    Each sample is compared against the model's learnable emotion prototypes.
    The objective pulls the sample towards its GT prototype and pushes it
    away from the hardest negative prototype using a cosine margin.

    L_PCL = max(0, margin - cos(f, p+) + cos(f, p-))
    """

    def __init__(self, feat_dim: int, num_classes: int = 7,
                 margin: float = 0.3, weight: float = 0.1):
        super().__init__()
        self.margin     = margin
        self.weight     = weight
        # Shared prototypes (updated during training via gradient)
        self.prototypes = nn.Parameter(
            F.normalize(torch.randn(num_classes, feat_dim), dim=-1)
        )

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, D]   — clip-level embeddings before classifier
            targets : [B]      — ground-truth class indices
        Returns:
            scalar loss
        """
        feat_norm   = F.normalize(features, dim=-1)           # [B, D]
        proto_norm  = F.normalize(self.prototypes, dim=-1)    # [C, D]

        cos_all     = torch.mm(feat_norm, proto_norm.T)       # [B, C]

        # Positive: cosine similarity to GT prototype
        pos_cos     = cos_all[torch.arange(len(targets)), targets]  # [B]

        # Negative: hardest negative prototype
        mask        = torch.ones_like(cos_all, dtype=torch.bool)
        mask[torch.arange(len(targets)), targets] = False
        neg_cos, _  = cos_all.masked_fill(~mask, -1e9).max(dim=-1)  # [B]

        loss        = F.relu(self.margin - pos_cos + neg_cos).mean()
        return self.weight * loss


class DyFormerLoss(nn.Module):
    """
    Combined training objective for DyFormer:
      L = L_IAL + λ_TCL * L_TCL + λ_PCL * L_PCL
    """

    def __init__(self, num_classes: int = 7, label_smoothing: float = 0.1,
                 ial_lam: float = 0.1, tcl_weight: float = 0.05,
                 pcl_weight: float = 0.1, feat_dim: int = 1024):
        super().__init__()
        self.ial = IntensityAwareLoss(num_classes, ial_lam, label_smoothing)
        self.tcl = TemporalConsistencyLoss(tcl_weight)
        self.pcl = PrototypeContrastiveLoss(feat_dim, num_classes,
                                            weight=pcl_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                bag_features: torch.Tensor = None,
                clip_features: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            logits       : [B, C]
            targets      : [B]
            bag_features : [B, T, D]  optional — for TCL
            clip_features: [B, D]     optional — for PCL
        """
        loss = self.ial(logits, targets)

        if bag_features is not None:
            loss = loss + self.tcl(bag_features)

        if clip_features is not None:
            loss = loss + self.pcl(clip_features, targets)

        return loss
