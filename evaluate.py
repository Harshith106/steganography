"""
evaluate.py – Full evaluation on test split.
Produces metrics CSV and sample output images.
"""

import argparse
import csv
import os
from pathlib import Path

import torch
import yaml
import numpy as np
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models import HidingNet, RevealingNet, EdgeAttention
from utils.dataset import SteganographyDataset
from utils.metrics import compute_psnr, compute_ssim, compute_re
from utils.attacks import AttackLayer


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(args):
    cfg = load_config(args.config)
    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")

    # ── Dataset ───────────────────────────────────────────────────────────────
    full_dataset = SteganographyDataset(
        cover_dir=cfg["data"]["bossbase_dir"],
        secret_dir=cfg["data"]["custom_dir"],
        image_size=cfg["data"]["image_size"],
    )
    n = len(full_dataset)
    n_train = int(n * cfg["data"]["train_split"])
    n_val   = int(n * cfg["data"]["val_split"])
    n_test  = n - n_train - n_val
    _, _, test_ds = torch.utils.data.random_split(
        full_dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg["training"]["seed"]),
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             num_workers=cfg["data"]["num_workers"])

    # ── Models ────────────────────────────────────────────────────────────────
    edge_attn  = EdgeAttention(cfg["model"]).to(device)
    hiding_net = HidingNet(cfg["model"]).to(device)
    reveal_net = RevealingNet(cfg["model"]).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    edge_attn.load_state_dict(ckpt["models"]["edge_attn"])
    hiding_net.load_state_dict(ckpt["models"]["hiding"])
    reveal_net.load_state_dict(ckpt["models"]["reveal"])
    edge_attn.eval(); hiding_net.eval(); reveal_net.eval()

    attack_layer = AttackLayer(cfg["attacks"])

    # ── Output dirs ───────────────────────────────────────────────────────────
    out_dir = Path(cfg["evaluation"]["output_dir"])
    (out_dir / "images").mkdir(parents=True, exist_ok=True)

    # ── Metrics accumulation ─────────────────────────────────────────────────
    rows = [["idx", "psnr_stego", "ssim_stego", "psnr_secret", "ssim_secret", "re"]]
    psnr_stego_list, ssim_stego_list = [], []
    psnr_secret_list, ssim_secret_list, re_list = [], [], []

    for idx, (cover, secret) in enumerate(test_loader):
        cover, secret = cover.to(device), secret.to(device)

        edge_feat   = edge_attn(cover)
        stego       = hiding_net(cover, secret, edge_feat)
        stego_att   = attack_layer(stego)
        secret_hat  = reveal_net(stego_att)

        ps = compute_psnr(stego, cover,      max_val=cfg["evaluation"]["psnr_max_val"])
        ss = compute_ssim(stego, cover,      window_size=cfg["evaluation"]["ssim_window_size"])
        pr = compute_psnr(secret_hat, secret, max_val=cfg["evaluation"]["psnr_max_val"])
        sr = compute_ssim(secret_hat, secret, window_size=cfg["evaluation"]["ssim_window_size"])
        re = compute_re(secret_hat, secret,  bit_depth=cfg["evaluation"]["bit_depth"])

        psnr_stego_list.append(ps); ssim_stego_list.append(ss)
        psnr_secret_list.append(pr); ssim_secret_list.append(sr)
        re_list.append(re)
        rows.append([idx, f"{ps:.4f}", f"{ss:.4f}", f"{pr:.4f}", f"{sr:.4f}", f"{re:.4f}"])

        if args.save_images and idx < args.num_save:
            save_image(
                torch.cat([cover, stego, secret, secret_hat], dim=0),
                out_dir / "images" / f"sample_{idx:04d}.png",
                nrow=4,
            )

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = {
        "PSNR_stego":  np.mean(psnr_stego_list),
        "SSIM_stego":  np.mean(ssim_stego_list),
        "PSNR_secret": np.mean(psnr_secret_list),
        "SSIM_secret": np.mean(ssim_secret_list),
        "RE":          np.mean(re_list),
    }
    print("\n=== Evaluation Results ===")
    for k, v in summary.items():
        print(f"  {k:<15}: {v:.4f}")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)
        writer.writerow([])
        writer.writerow(["mean"] + [f"{v:.4f}" for v in summary.values()])
    print(f"\nMetrics saved → {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      default="config.yaml")
    parser.add_argument("--checkpoint",  required=True, help="Path to .pth checkpoint")
    parser.add_argument("--save_images", action="store_true")
    parser.add_argument("--num_save",    type=int, default=20)
    evaluate(parser.parse_args())
