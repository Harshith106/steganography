"""
models/edge_attention.py – Module 1
Edge-aware attention module.

Extracts edge maps via a Sobel-based detector
and produces a spatial attention mask to guide the hiding network
toward embedding data in high-frequency (edge) regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SobelEdgeDetector(nn.Module):
    """Fixed Sobel-kernel edge detector (no learnable parameters)."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        # shape: (1, 1, 3, 3) — applied per-channel via groups
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) image tensor in [0, 1]
        Returns:
            edge_map: (B, 1, H, W) magnitude map in [0, 1]
        """
        # Convert to grayscale
        gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        gx = F.conv2d(gray, self.kx, padding=1)
        gy = F.conv2d(gray, self.ky, padding=1)
        magnitude = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        return torch.sigmoid(magnitude)


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation style channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        w = self.pool(x).view(B, C)
        w = self.fc(w).view(B, C, 1, 1)
        return x * w


class EdgeAttention(nn.Module):
    """
    Module 1 – Edge Attention.

    Given a cover image:
      1. Compute a hard edge map (Sobel).
      2. Refine through lightweight conv layers with channel attention.
      3. Return a spatial attention feature map to be fused in HidingNet.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        in_ch   = cfg["in_channels"]        # 3
        base_ch = cfg["base_channels"]      # 64
        red     = cfg["attention_reduction"] # 16

        self.sobel = SobelEdgeDetector()

        # Edge embedding branch
        self.edge_embed = nn.Sequential(
            nn.Conv2d(1, base_ch // 2, 3, padding=1),
            nn.InstanceNorm2d(base_ch // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, base_ch, 3, padding=1),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )

        # Cover embedding branch
        self.cover_embed = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )

        # Fusion + attention
        self.fusion = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 1),
            nn.InstanceNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )
        self.channel_attn = ChannelAttention(base_ch, reduction=red)

        # Spatial gate (outputs single-channel weight in [0,1])
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(base_ch, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, cover: torch.Tensor):
        """
        Args:
            cover: (B, 3, H, W)
        Returns:
            attn_feat:   (B, base_ch, H, W) — rich feature map for HidingNet
            spatial_map: (B, 1, H, W)       — visualisable attention weights
        """
        edge_map     = self.sobel(cover)                     # (B,1,H,W)
        edge_feat    = self.edge_embed(edge_map)              # (B,C,H,W)
        cover_feat   = self.cover_embed(cover)                # (B,C,H,W)
        fused        = self.fusion(torch.cat([edge_feat, cover_feat], dim=1))
        attended     = self.channel_attn(fused)
        spatial_map  = self.spatial_gate(attended)            # (B,1,H,W)
        attn_feat    = attended * spatial_map
        return attn_feat, spatial_map
