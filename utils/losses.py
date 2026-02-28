"""
utils/losses.py – All loss functions.

  • HidingLoss    – cover fidelity (L1 + SSIM + edge-aware + optional LPIPS)
  • RevealingLoss – secret recovery (L1 + SSIM)
  • DiscriminatorLoss – LSGAN (least-squares) adversarial loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lpips as lpips_lib
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


# ─── SSIM ────────────────────────────────────────────────────────────────────

def _gaussian_kernel(window_size: int, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.outer(g)


def ssim_loss(pred: torch.Tensor, target: torch.Tensor,
              window_size: int = 11) -> torch.Tensor:
    """Returns 1 - SSIM (so lower is better)."""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    B, C, H, W = pred.shape
    kernel = _gaussian_kernel(window_size).to(pred.device)
    kernel = kernel.expand(C, 1, window_size, window_size)

    mu_p  = F.conv2d(pred,   kernel, padding=window_size//2, groups=C)
    mu_t  = F.conv2d(target, kernel, padding=window_size//2, groups=C)
    mu_pp = mu_p ** 2
    mu_tt = mu_t ** 2
    mu_pt = mu_p * mu_t

    sig_pp = F.conv2d(pred   * pred,   kernel, padding=window_size//2, groups=C) - mu_pp
    sig_tt = F.conv2d(target * target, kernel, padding=window_size//2, groups=C) - mu_tt
    sig_pt = F.conv2d(pred   * target, kernel, padding=window_size//2, groups=C) - mu_pt

    ssim_map = ((2 * mu_pt + C1) * (2 * sig_pt + C2)) / \
               ((mu_pp + mu_tt + C1) * (sig_pp + sig_tt + C2))
    return 1.0 - ssim_map.mean()


# ─── Hiding Loss ─────────────────────────────────────────────────────────────

class HidingLoss(nn.Module):
    """
    L_hide = λ_l1 * L1(stego, cover)
           + λ_ssim * SSIM(stego, cover)
           + λ_edge * L1(stego * edge_attn, cover * edge_attn)
           + λ_lpips * LPIPS(stego, cover)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.lambda_hiding = cfg["lambda_hiding"]
        self.lambda_edge   = cfg["lambda_edge"]
        self.lambda_lpips  = cfg.get("lambda_lpips", 0.0)
        self.ssim_window   = cfg["ssim_window_size"]

        if self.lambda_lpips > 0 and LPIPS_AVAILABLE:
            self.lpips_fn = lpips_lib.LPIPS(net="alex")
        else:
            self.lpips_fn = None

    def forward(self, stego: torch.Tensor, cover: torch.Tensor,
                edge_feat) -> torch.Tensor:
        if isinstance(edge_feat, tuple):
            spatial_map = edge_feat[1]  # (B,1,H,W) weights
        else:
            spatial_map = None

        l1   = F.l1_loss(stego, cover)
        lss  = ssim_loss(stego, cover, self.ssim_window)
        loss = self.lambda_hiding * (l1 + lss)

        if spatial_map is not None:
            edge_l1 = F.l1_loss(stego * spatial_map, cover * spatial_map)
            loss = loss + self.lambda_edge * edge_l1

        if self.lpips_fn is not None and self.lambda_lpips > 0:
            # LPIPS expects [-1, 1]
            loss = loss + self.lambda_lpips * self.lpips_fn(
                stego * 2 - 1, cover * 2 - 1
            ).mean()

        return loss


# ─── Revealing Loss ───────────────────────────────────────────────────────────

class RevealingLoss(nn.Module):
    """
    L_reveal = λ_secret * (L1(secret_hat, secret) + SSIM(secret_hat, secret))
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.lambda_secret = cfg["lambda_secret"]
        self.ssim_window   = cfg["ssim_window_size"]

    def forward(self, secret_hat: torch.Tensor,
                secret: torch.Tensor) -> torch.Tensor:
        l1  = F.l1_loss(secret_hat, secret)
        lss = ssim_loss(secret_hat, secret, self.ssim_window)
        return self.lambda_secret * (l1 + lss)


# ─── Discriminator Loss (LSGAN) ───────────────────────────────────────────────

class DiscriminatorLoss(nn.Module):
    """
    LSGAN: E[(D(cover) - 1)^2] + E[D(stego)^2]
    """

    def forward(self, real_pred: torch.Tensor,
                fake_pred: torch.Tensor) -> torch.Tensor:
        real_loss = F.mse_loss(real_pred, torch.ones_like(real_pred))
        fake_loss = F.mse_loss(fake_pred, torch.zeros_like(fake_pred))
        return 0.5 * (real_loss + fake_loss)
