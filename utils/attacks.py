"""
utils/attacks.py – Differentiable / non-differentiable attack transforms.

Supported attacks:
  • JPEG compression  (approx. differentiable via DiffJPEG or PIL round-trip)
  • Gaussian blur
  • Gaussian additive noise
  • Salt-and-pepper noise
  • Rotation
  • Random crop-and-resize

AttackLayer randomly applies one (or none) of these transforms per sample
with probability `attack_prob` from the config.
"""

import random
import io
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np


# ─── Individual attacks ───────────────────────────────────────────────────────

def jpeg_attack(x: torch.Tensor, quality: int) -> torch.Tensor:
    """Lossy JPEG round-trip via PIL (non-differentiable, CPU)."""
    device = x.device
    B, C, H, W = x.shape
    out = []
    for img in x.cpu():
        pil = TF.to_pil_image(img.clamp(0, 1))
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out.append(TF.to_tensor(Image.open(buf)))
    return torch.stack(out).to(device)


def gaussian_blur_attack(x: torch.Tensor, sigma: float,
                         kernel_size: int = 5) -> torch.Tensor:
    """Gaussian blur using separable 1-D kernels."""
    if sigma < 1e-4:
        return x
    # Ensure kernel_size is odd
    ks = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    coords = torch.arange(ks, dtype=torch.float32, device=x.device) - ks // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    k2d = g.unsqueeze(1) @ g.unsqueeze(0)                    # (ks, ks)
    kernel = k2d.expand(x.shape[1], 1, ks, ks)
    return F.conv2d(x, kernel, padding=ks // 2, groups=x.shape[1])


def gaussian_noise_attack(x: torch.Tensor, std: float) -> torch.Tensor:
    if std < 1e-6:
        return x
    return (x + torch.randn_like(x) * std).clamp(0.0, 1.0)


def salt_pepper_attack(x: torch.Tensor, amount: float) -> torch.Tensor:
    """Add salt-and-pepper noise."""
    if amount < 1e-6:
        return x
    noise = torch.rand_like(x)
    out = x.clone()
    out[noise < amount / 2]       = 0.0
    out[noise > 1 - amount / 2]   = 1.0
    return out


def rotation_attack(x: torch.Tensor, degrees: float) -> torch.Tensor:
    angle = random.uniform(-degrees, degrees)
    return TF.rotate(x, angle)


def crop_resize_attack(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Random crop to `scale` × original size, then resize back."""
    B, C, H, W = x.shape
    ch = int(H * scale)
    cw = int(W * scale)
    top  = random.randint(0, H - ch)
    left = random.randint(0, W - cw)
    cropped = x[:, :, top:top+ch, left:left+cw]
    return F.interpolate(cropped, size=(H, W), mode="bilinear", align_corners=False)


# ─── AttackLayer ──────────────────────────────────────────────────────────────

class AttackLayer(nn.Module):
    """
    Randomly applies one attack (or identity) to a batch of stego images.
    During inference / when attacks are disabled, acts as nn.Identity.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.enabled     = cfg.get("enabled", True)
        self.attack_prob = cfg.get("attack_prob", 0.5)

        self.jpeg_range      = tuple(cfg.get("jpeg_quality_range",        [50, 95]))
        self.blur_sigma      = tuple(cfg.get("gaussian_sigma_range",       [0.0, 2.0]))
        self.sp_amount       = tuple(cfg.get("salt_pepper_amount_range",   [0.0, 0.05]))
        self.noise_std       = tuple(cfg.get("gaussian_noise_std_range",   [0.0, 0.02]))
        self.rotation_deg    = cfg.get("rotation_degrees", 5)
        self.crop_scale      = tuple(cfg.get("crop_scale_range",           [0.9, 1.0]))

        self._attack_fns = [
            self._jpeg,
            self._blur,
            self._noise,
            self._salt_pepper,
            self._rotation,
            self._crop_resize,
        ]

    # ── Wrappers ──────────────────────────────────────────────────────────────

    def _jpeg(self, x):
        q = random.randint(*[int(v) for v in self.jpeg_range])
        return jpeg_attack(x, q)

    def _blur(self, x):
        s = random.uniform(*self.blur_sigma)
        return gaussian_blur_attack(x, s)

    def _noise(self, x):
        std = random.uniform(*self.noise_std)
        return gaussian_noise_attack(x, std)

    def _salt_pepper(self, x):
        amt = random.uniform(*self.sp_amount)
        return salt_pepper_attack(x, amt)

    def _rotation(self, x):
        return rotation_attack(x, self.rotation_deg)

    def _crop_resize(self, x):
        scale = random.uniform(*self.crop_scale)
        return crop_resize_attack(x, scale)

    # ── Forward ───────────────────────────────────────────────────────────────

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled or not self.training:
            return x
        if random.random() > self.attack_prob:
            return x
        fn = random.choice(self._attack_fns)
        return fn(x)
