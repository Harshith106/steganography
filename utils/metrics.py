"""
utils/metrics.py – PSNR, SSIM, Relative Error (Re).
All functions operate on (B, C, H, W) tensors in [0, 1].
"""

import torch
import torch.nn.functional as F
import numpy as np


# ─── PSNR ────────────────────────────────────────────────────────────────────

def compute_psnr(pred: torch.Tensor, target: torch.Tensor,
                 max_val: float = 1.0) -> float:
    """
    Peak Signal-to-Noise Ratio (dB), averaged over the batch.
    PSNR = 20 * log10(max_val) - 10 * log10(MSE)
    """
    with torch.no_grad():
        mse = F.mse_loss(pred, target, reduction="none")
        mse = mse.mean(dim=[1, 2, 3])          # (B,)
        psnr = 20 * np.log10(max_val) - 10 * torch.log10(mse + 1e-10)
        return psnr.mean().item()


# ─── SSIM ────────────────────────────────────────────────────────────────────

def _gaussian_kernel_1d(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _create_window(window_size: int, channels: int) -> torch.Tensor:
    k1d = _gaussian_kernel_1d(window_size)
    k2d = k1d.unsqueeze(1) @ k1d.unsqueeze(0)       # (W, W)
    window = k2d.unsqueeze(0).unsqueeze(0)           # (1, 1, W, W)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(pred: torch.Tensor, target: torch.Tensor,
                 window_size: int = 11, data_range: float = 1.0) -> float:
    """
    Structural Similarity Index, averaged over the batch.
    """
    with torch.no_grad():
        B, C, H, W = pred.shape
        window = _create_window(window_size, C).to(pred.device)

        pad = window_size // 2
        mu1 = F.conv2d(pred,   window, padding=pad, groups=C)
        mu2 = F.conv2d(target, window, padding=pad, groups=C)

        mu1_sq  = mu1 ** 2
        mu2_sq  = mu2 ** 2
        mu12    = mu1 * mu2

        sigma1_sq = F.conv2d(pred   * pred,   window, padding=pad, groups=C) - mu1_sq
        sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=C) - mu2_sq
        sigma12   = F.conv2d(pred   * target, window, padding=pad, groups=C) - mu12

        C1 = (0.01 * data_range) ** 2
        C2 = (0.03 * data_range) ** 2

        ssim_map = ((2 * mu12 + C1) * (2 * sigma12 + C2)) / \
                   ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean().item()


# ─── Relative Error ──────────────────────────────────────────────────────────

def compute_re(pred: torch.Tensor, target: torch.Tensor,
               bit_depth: int = 8) -> float:
    """
    Relative Error (Re) expressed as a fraction of the full intensity range.

    RE = mean(|pred - target|) / max_val
    where max_val = 2^bit_depth - 1  (but tensors are in [0,1] here,
    so max_val = 1.0).
    """
    with torch.no_grad():
        max_val = 1.0  # tensors normalised to [0,1]
        re = F.l1_loss(pred, target) / max_val
        return re.item()


# ─── Convenience: all at once ─────────────────────────────────────────────────

def compute_all_metrics(pred: torch.Tensor, target: torch.Tensor,
                        cfg: dict) -> dict:
    """Return dict with psnr, ssim, re."""
    return {
        "psnr": compute_psnr(pred, target, max_val=cfg["psnr_max_val"]),
        "ssim": compute_ssim(pred, target, window_size=cfg["ssim_window_size"]),
        "re":   compute_re(pred,   target, bit_depth=cfg["bit_depth"]),
    }
