"""
models/revealing_net.py – Module 4
Secret-revealing (decoder) network.

Extracts the hidden secret image from a (possibly attacked) stego image.
Architecture: U-Net style encoder-decoder.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_relu(in_ch, out_ch, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride,
                  padding=kernel // 2, bias=False),
        nn.InstanceNorm2d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.InstanceNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class RevealingNet(nn.Module):
    """
    Module 4 – Revealing Network.

    Input:  stego image  (B, 3, H, W)
    Output: secret_hat   (B, 3, H, W)  in [0, 1]
    """

    def __init__(self, cfg: dict):
        super().__init__()
        in_ch   = cfg["in_channels"]    # 3
        base_ch = cfg["base_channels"]  # 64

        # ── Encoder ──────────────────────────────────────────────────────────
        self.enc1 = _conv_bn_relu(in_ch, base_ch)
        self.enc2 = _conv_bn_relu(base_ch,     base_ch * 2,  stride=2)
        self.enc3 = _conv_bn_relu(base_ch * 2, base_ch * 4,  stride=2)
        self.enc4 = _conv_bn_relu(base_ch * 4, base_ch * 8,  stride=2)

        # ── Bottleneck ───────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            ResBlock(base_ch * 8),
            ResBlock(base_ch * 8),
            ResBlock(base_ch * 8),
        )

        # ── Decoder ──────────────────────────────────────────────────────────
        self.up3   = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 2, stride=2)
        self.dec3  = _conv_bn_relu(base_ch * 8, base_ch * 4)

        self.up2   = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2  = _conv_bn_relu(base_ch * 4, base_ch * 2)

        self.up1   = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1  = _conv_bn_relu(base_ch * 2, base_ch)

        # ── Output head ──────────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Conv2d(base_ch, in_ch, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, stego: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(stego)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        b  = self.bottleneck(e4)

        d3 = self.up3(b)
        d3 = self._match_and_cat(d3, e3)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = self._match_and_cat(d2, e2)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = self._match_and_cat(d1, e1)
        d1 = self.dec1(d1)

        return self.head(d1)

    @staticmethod
    def _match_and_cat(x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear",
                              align_corners=False)
        return torch.cat([x, skip], dim=1)
