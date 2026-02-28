"""
models/hiding_net.py – Module 2
Steganographic hiding network.

Encodes a secret image into a cover image guided by edge-attention
features, producing a visually indistinguishable stego image.
Architecture: Dense encoder-decoder with skip connections.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Building Blocks ─────────────────────────────────────────────────────────

class DenseLayer(nn.Module):
    def __init__(self, in_ch: int, growth: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.InstanceNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat([x, self.conv(x)], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_ch: int, num_layers: int, growth: int):
        super().__init__()
        layers, ch = [], in_ch
        for _ in range(num_layers):
            layers.append(DenseLayer(ch, growth))
            ch += growth
        self.block = nn.Sequential(*layers)
        self.out_channels = ch

    def forward(self, x):
        return self.block(x)


class TransitionDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
        )

    def forward(self, x):
        return self.op(x)


class TransitionUp(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up  = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.norm = nn.InstanceNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.up(x)))


# ─── Main Module ─────────────────────────────────────────────────────────────

class HidingNet(nn.Module):
    """
    Module 2 – Hiding Network.

    Inputs:
        cover      : (B, 3, H, W)
        secret     : (B, 3, H, W)
        edge_feat  : (B, base_ch, H, W)  from EdgeAttention

    Output:
        stego      : (B, 3, H, W)  cover + hidden secret
    """

    def __init__(self, cfg: dict):
        super().__init__()
        in_ch    = cfg["in_channels"]       # 3
        base_ch  = cfg["base_channels"]     # 64
        growth   = cfg["growth_rate"]       # 32
        n_dense  = cfg["num_dense_blocks"]  # 4

        # ── Encode cover + secret jointly ────────────────────────────────────
        self.stem = nn.Conv2d(in_ch * 2 + base_ch, base_ch, 3, padding=1, bias=False)

        # Encoder
        self.enc_blocks, self.transitions_down = nn.ModuleList(), nn.ModuleList()
        ch = base_ch
        skip_chs = []
        for _ in range(n_dense):
            blk = DenseBlock(ch, num_layers=4, growth=growth)
            self.enc_blocks.append(blk)
            skip_chs.append(blk.out_channels)
            td  = TransitionDown(blk.out_channels, blk.out_channels // 2)
            self.transitions_down.append(td)
            ch  = blk.out_channels // 2

        # Bottleneck
        self.bottleneck = DenseBlock(ch, num_layers=4, growth=growth)
        ch = self.bottleneck.out_channels

        # Decoder
        self.transitions_up, self.dec_blocks = nn.ModuleList(), nn.ModuleList()
        for skip_ch in reversed(skip_chs):
            tu  = TransitionUp(ch, skip_ch)
            self.transitions_up.append(tu)
            blk = DenseBlock(skip_ch * 2, num_layers=4, growth=growth)
            self.dec_blocks.append(blk)
            ch  = blk.out_channels

        # Output head
        self.head = nn.Sequential(
            nn.Conv2d(ch, in_ch, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, cover: torch.Tensor, secret: torch.Tensor,
                edge_feat) -> torch.Tensor:
        if isinstance(edge_feat, tuple):
            edge_feat = edge_feat[0]          # unpack (feat, spatial_map)

        x = self.stem(torch.cat([cover, secret, edge_feat], dim=1))

        # Encode
        skips = []
        for blk, td in zip(self.enc_blocks, self.transitions_down):
            x = blk(x); skips.append(x); x = td(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decode
        for tu, blk, skip in zip(self.transitions_up, self.dec_blocks, reversed(skips)):
            x = tu(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                                  align_corners=False)
            x = blk(torch.cat([x, skip], dim=1))

        residual = self.head(x)
        stego    = torch.clamp(cover + residual, 0.0, 1.0)
        return stego
