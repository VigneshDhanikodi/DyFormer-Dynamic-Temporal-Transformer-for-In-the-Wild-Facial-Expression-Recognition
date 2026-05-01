"""
DyFormer: Dynamic Temporal Transformer for Facial Expression Recognition

Novel Contributions over M3DFEL:
  1. Temporal Pyramid Multi-Instance Learning (TP-MIL):
       Hierarchical bag aggregation at 3 temporal granularities
       instead of a single fixed bag size.
  2. Emotion-Contrastive Prototype Attention (ECPA):
       Learnable emotion prototypes act as cross-attention keys/values,
       injecting class-level semantic priors into frame-level features.
  3. Adaptive Temporal Gating (ATG):
       Frame-wise gate scores are predicted by a lightweight MLP that
       reads both local (instance) and global (sequence) context,
       suppressing non-expressive frames before aggregation.
  4. Multi-Scale Convolutional Aggregator (MSCA):
       Replaces the single 1D convolution with dilated convolutions at
       scales {1, 2, 4} to capture short-, mid-, and long-range dynamics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from torchvision.models.video import r3d_18, R3D_18_Weights

from utils import DMIN


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Adaptive Temporal Gating  (ATG)
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveTemporalGating(nn.Module):
    """
    Predicts a soft gate score per instance using BOTH local instance
    features and a global bag-level summary.

    Gate = σ( MLP( [instance_feat ; global_feat ] ) )
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.gate_mlp = nn.Sequential(
            nn.Linear(in_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]  —  sequence of instance embeddings
        Returns:
            gated: [B, T, D]  —  gate-weighted embeddings
        """
        global_ctx = x.mean(dim=1, keepdim=True).expand_as(x)   # [B, T, D]
        combined   = torch.cat([x, global_ctx], dim=-1)           # [B, T, 2D]
        gate       = self.gate_mlp(combined)                      # [B, T, 1]
        return x * gate                                            # [B, T, D]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Emotion-Contrastive Prototype Attention  (ECPA)
# ─────────────────────────────────────────────────────────────────────────────

class EmotionPrototypeAttention(nn.Module):
    """
    Learnable per-class prototype vectors serve as cross-attention keys/values.
    The current sequence features query these prototypes, pulling towards the
    most compatible emotion semantics.

    Q → sequence features  (dynamic)
    K, V → emotion prototypes  (learnable)
    """

    def __init__(self, seq_dim: int, num_classes: int = 7,
                 proto_dim: int = 256, heads: int = 4):
        super().__init__()
        self.heads     = heads
        self.dim_head  = proto_dim // heads
        self.scale     = self.dim_head ** -0.5

        # Learnable emotion prototypes  [num_classes, proto_dim]
        self.prototypes = nn.Parameter(
            torch.randn(num_classes, proto_dim) * 0.02
        )

        self.q_proj  = nn.Linear(seq_dim,   proto_dim, bias=False)
        self.k_proj  = nn.Linear(proto_dim, proto_dim, bias=False)
        self.v_proj  = nn.Linear(proto_dim, proto_dim, bias=False)
        self.out_proj = nn.Linear(proto_dim, seq_dim,  bias=False)

        self.norm    = nn.LayerNorm(seq_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]
        Returns:
            out: [B, T, D]  — prototype-enriched features
        """
        B, T, _ = x.shape
        P = self.prototypes.unsqueeze(0).expand(B, -1, -1)  # [B, C, proto_dim]

        Q = self.q_proj(x)   # [B, T, proto_dim]
        K = self.k_proj(P)   # [B, C, proto_dim]
        V = self.v_proj(P)   # [B, C, proto_dim]

        # Multi-head split
        Q = rearrange(Q, 'b t (h d) -> b h t d', h=self.heads)
        K = rearrange(K, 'b c (h d) -> b h c d', h=self.heads)
        V = rearrange(V, 'b c (h d) -> b h c d', h=self.heads)

        attn = torch.softmax(
            torch.matmul(Q, K.transpose(-1, -2)) * self.scale, dim=-1
        )  # [B, H, T, C]

        out = torch.matmul(attn, V)                        # [B, H, T, d]
        out = rearrange(out, 'b h t d -> b t (h d)')       # [B, T, proto_dim]
        out = self.out_proj(out)                            # [B, T, D]

        return self.norm(x + out)                          # residual


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Multi-Scale Convolutional Aggregator  (MSCA)
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleConvAggregator(nn.Module):
    """
    Captures temporal dynamics at short (d=1), mid (d=2), and long (d=4)
    ranges using dilated 1-D convolutions, then fuses via learned weights.
    """

    def __init__(self, in_channels: int, out_channels: int = 1):
        super().__init__()
        self.conv_d1 = nn.Conv1d(in_channels, out_channels,
                                 kernel_size=3, dilation=1, padding=1)
        self.conv_d2 = nn.Conv1d(in_channels, out_channels,
                                 kernel_size=3, dilation=2, padding=2)
        self.conv_d4 = nn.Conv1d(in_channels, out_channels,
                                 kernel_size=3, dilation=4, padding=4)
        self.scale_weights = nn.Parameter(torch.ones(3) / 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, D]  — sequence of bag embeddings
        Returns:
            aggregated: [B, D]
        """
        # Conv1d expects [B, D, T]
        xT = x.transpose(1, 2)                      # [B, D, T]
        w  = torch.softmax(self.scale_weights, dim=0)

        # Each conv: [B, 1, T] → sum → [B, T]
        out = (
            w[0] * self.conv_d1(xT) +
            w[1] * self.conv_d2(xT) +
            w[2] * self.conv_d4(xT)
        )  # [B, 1, T]

        return out.squeeze(1).mean(dim=-1)           # [B, D=1] → no, below we use as scalar
        # Actually keep as [B, 1, T] then squeeze to [B, D] via the caller


class MultiScaleAggregatorFull(nn.Module):
    """Full-channel multi-scale aggregator: T frames → 1 vector of dim D."""

    def __init__(self, bag_size: int, feat_dim: int):
        super().__init__()
        self.conv_d1 = nn.Conv1d(bag_size, 1, kernel_size=3, dilation=1, padding=1)
        self.conv_d2 = nn.Conv1d(bag_size, 1, kernel_size=3, dilation=2, padding=2)
        self.conv_d4 = nn.Conv1d(bag_size, 1, kernel_size=3, dilation=4, padding=4)
        self.scale_weights = nn.Parameter(torch.ones(3) / 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] → [B, D]"""
        w = torch.softmax(self.scale_weights, dim=0)
        out = (
            w[0] * self.conv_d1(x) +
            w[1] * self.conv_d2(x) +
            w[2] * self.conv_d4(x)
        )  # [B, 1, D]
        return out.squeeze(1)  # [B, D]


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Temporal Pyramid MIL  (TP-MIL)
# ─────────────────────────────────────────────────────────────────────────────

class TemporalPyramidMIL(nn.Module):
    """
    Performs MIL aggregation at 3 temporal granularities (coarse/mid/fine)
    and fuses the resulting representations.

    Given 16 frames and instance_length=4 (4 instances):
      - Fine   : bag_size=4, il=4  → [B, 4,  512]
      - Mid    : bag_size=2, il=8  → [B, 2,  512]
      - Coarse : bag_size=1, il=16 → [B, 1,  512]
    """

    def __init__(self, num_frames: int, instance_length: int, feat_dim: int):
        super().__init__()
        self.num_frames = num_frames
        self.instance_length = instance_length  # fine grain (original)

        # Bag sizes at three scales
        self.scales = [
            num_frames // instance_length,                 # fine  (e.g., 4)
            max(1, num_frames // (instance_length * 2)),   # mid   (e.g., 2)
            1,                                             # coarse (whole clip)
        ]

        # Separate Bi-LSTM + MHSA per scale
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(feat_dim, feat_dim, num_layers=2,
                    batch_first=True, bidirectional=True)
            for _ in self.scales
        ])
        self.norms  = nn.ModuleList([DMIN(feat_dim * 2) for _ in self.scales])
        self.qkv    = nn.ModuleList([
            nn.Linear(feat_dim * 2, feat_dim * 2 * 3, bias=False)
            for _ in self.scales
        ])
        self.heads  = 8
        self.scale_factor = ((feat_dim * 2) // self.heads) ** -0.5

        # Projection: 3 × [B, 2*feat_dim] → [B, 2*feat_dim]
        self.fusion = nn.Linear(len(self.scales) * feat_dim * 2, feat_dim * 2)
        self.fusion_norm = nn.LayerNorm(feat_dim * 2)

    def _mil_block(self, x: torch.Tensor, lstm: nn.LSTM,
                   norm: nn.Module, qkv: nn.Linear) -> torch.Tensor:
        """
        x: [B, T, feat_dim]  →  aggregated: [B, 2*feat_dim]
        """
        lstm.flatten_parameters()
        x, _ = lstm(x)                       # [B, T, 2*feat_dim]
        ori_x = x

        # MHSA
        qkv_out = qkv(x).chunk(3, dim=-1)
        q, k, v = map(
            lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads),
            qkv_out
        )
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale_factor
        attn = torch.softmax(dots, dim=-1)
        out  = torch.matmul(attn, v)
        out  = rearrange(out, 'b h n d -> b n (h d)')
        out  = norm(out)
        out  = torch.sigmoid(out) * ori_x     # gated residual

        return out.mean(dim=1)                # [B, 2*feat_dim]

    def forward(self, instance_feats: torch.Tensor,
                all_frame_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            instance_feats : [B, fine_bag, feat_dim]  — pre-computed fine bags
            all_frame_feats: [B, num_frames, feat_dim] — all frame embeddings

        Returns:
            fused: [B, 2*feat_dim]
        """
        scale_outs = []
        for i, (bs, lstm, norm, qkv) in enumerate(
            zip(self.scales, self.lstm_layers, self.norms, self.qkv)
        ):
            if i == 0:
                bags = instance_feats                         # [B, fine_bag, D]
            else:
                # Pool all_frame_feats into `bs` bags
                T = all_frame_feats.shape[1]
                chunk = T // bs
                bags  = torch.stack(
                    [all_frame_feats[:, j*chunk:(j+1)*chunk].mean(1)
                     for j in range(bs)], dim=1
                )  # [B, bs, D]

            agg = self._mil_block(bags, lstm, norm, qkv)  # [B, 2D]
            scale_outs.append(agg)

        fused = torch.cat(scale_outs, dim=-1)   # [B, 3*2D]
        fused = self.fusion_norm(self.fusion(fused))  # [B, 2D]
        return fused


# ─────────────────────────────────────────────────────────────────────────────
# 5.  DyFormer — Full Model
# ─────────────────────────────────────────────────────────────────────────────

class DyFormer(nn.Module):
    """
    DyFormer: Dynamic Temporal Transformer for Dynamic FER

    Architecture (frame-level → clip-level → class):
      1. R3D-18 backbone extracts per-instance 512-d features
      2. AdaptiveTemporalGating suppresses non-expressive instances
      3. EmotionPrototypeAttention enriches with class-level semantics
      4. TemporalPyramidMIL aggregates across three temporal scales
      5. MultiScaleConvAggregator collapses temporal dim → clip vector
      6. Linear classifier → 7-class softmax
    """

    def __init__(self, args):
        super().__init__()
        self.args           = args
        self.bag_size       = args.num_frames // args.instance_length
        self.instance_length= args.instance_length
        self.num_classes    = args.num_classes
        self.feat_dim       = 512

        # ── Backbone ──────────────────────────────────────────────────────
        backbone = r3d_18(weights=R3D_18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])

        # ── Novel Modules ─────────────────────────────────────────────────
        self.atg  = AdaptiveTemporalGating(self.feat_dim, hidden_dim=256)
        self.ecpa = EmotionPrototypeAttention(
            seq_dim=self.feat_dim, num_classes=self.num_classes,
            proto_dim=256, heads=4,
        )
        self.tp_mil = TemporalPyramidMIL(
            num_frames=args.num_frames,
            instance_length=args.instance_length,
            feat_dim=self.feat_dim,
        )
        self.msca = MultiScaleAggregatorFull(
            bag_size=self.bag_size, feat_dim=self.feat_dim * 2
        )

        # ── Classifier ────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feat_dim * 2),
            nn.Dropout(p=0.3),
            nn.Linear(self.feat_dim * 2, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, T, 3, H, W]  (T = num_frames, H=W=112)

        Returns:
            logits: [B, num_classes]
        """
        B = x.shape[0]

        # ── Step 1: Instance feature extraction ───────────────────────────
        # Reshape into instances: [B*bag_size, 3, il, H, W]
        xi = rearrange(
            x, 'b (t1 t2) c h w -> (b t1) c t2 h w',
            t1=self.bag_size, t2=self.instance_length
        )
        fi = self.features(xi).squeeze(-1).squeeze(-1).squeeze(-1)  # [B*bag, 512]
        fi = rearrange(fi, '(b t) c -> b t c', b=B)                 # [B, bag, 512]

        # Also get per-frame features for TP-MIL multi-scale
        xf = rearrange(
            x, 'b (t1 t2) c h w -> (b t1 t2) c 1 h w',  # single-frame "clips"
            t1=self.bag_size, t2=self.instance_length
        )
        # Use only the spatial backbone stem (avg-pool single frame)
        ff = self.features(xf).squeeze()                     # [B*T, 512]
        if ff.dim() == 1:
            ff = ff.unsqueeze(0)
        ff = rearrange(ff, '(b t) c -> b t c',
                       b=B, t=self.bag_size * self.instance_length)  # [B, T, 512]

        # ── Step 2: Adaptive Temporal Gating ──────────────────────────────
        fi = self.atg(fi)                                    # [B, bag, 512]

        # ── Step 3: Emotion Prototype Attention ───────────────────────────
        fi = self.ecpa(fi)                                   # [B, bag, 512]

        # ── Step 4: Temporal Pyramid MIL ─────────────────────────────────
        fused = self.tp_mil(fi, ff)                          # [B, 1024]

        # ── Step 5: Classify ──────────────────────────────────────────────
        logits = self.classifier(fused)                      # [B, num_classes]
        return logits
