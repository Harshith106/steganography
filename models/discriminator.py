"""
models/discriminator.py – Module 3
PatchGAN-style discriminator.

Classifies whether an image is a genuine cover or a stego image
at patch level, providing an adversarial signal to the hiding network.
"""

import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int, stride: int = 2,
                norm: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm2d(out_ch))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class Discriminator(nn.Module):
    """
    Module 3 – PatchGAN Discriminator.

    Input:  image  (B, 3, H, W)
    Output: patch scores  (B, 1, H', W')

    Use `.mean()` over the patch map for scalar loss computation.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        in_ch   = cfg["in_channels"]   # 3
        base_ch = cfg["base_channels"] # 64

        self.net = nn.Sequential(
            # Layer 1 – no norm on first layer (standard PatchGAN convention)
            _conv_block(in_ch,       base_ch,     stride=2, norm=False),
            # Layer 2
            _conv_block(base_ch,     base_ch * 2, stride=2),
            # Layer 3
            _conv_block(base_ch * 2, base_ch * 4, stride=2),
            # Layer 4 – stride 1 to keep resolution
            _conv_block(base_ch * 4, base_ch * 8, stride=1),
            # Output – single channel patch map
            nn.Conv2d(base_ch * 8, 1, 4, stride=1, padding=1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
