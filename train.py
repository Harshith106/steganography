"""
train.py – Main training script.
All hyperparameters are read from config.yaml.
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import yaml

from models import HidingNet, RevealingNet, Discriminator, EdgeAttention
from utils.dataset import SteganographyDataset
from utils.losses import HidingLoss, RevealingLoss, DiscriminatorLoss
from utils.metrics import compute_psnr, compute_ssim
from utils.attacks import AttackLayer


# ─── Helpers ─────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_checkpoint(state: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    print(f"  [ckpt] saved → {path}")


def load_checkpoint(path: Path, models: dict, optimizers: dict):
    ckpt = torch.load(path, map_location="cpu")
    for k, m in models.items():
        m.load_state_dict(ckpt["models"][k])
    for k, opt in optimizers.items():
        opt.load_state_dict(ckpt["optimizers"][k])
    return ckpt["epoch"], ckpt.get("best_psnr", 0.0)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["training"]["seed"])

    device = torch.device(cfg["training"]["device"] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    full_dataset = SteganographyDataset(
        cover_dir=cfg["data"]["bossbase_dir"],
        secret_dir=cfg["data"]["custom_dir"],
        image_size=cfg["data"]["image_size"],
    )
    n = len(full_dataset)
    n_train = int(n * cfg["data"]["train_split"])
    n_val   = int(n * cfg["data"]["val_split"])
    n_test  = n - n_train - n_val
    train_ds, val_ds, _ = torch.utils.data.random_split(
        full_dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg["training"]["seed"]),
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=True, num_workers=cfg["data"]["num_workers"], pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"],
        shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True,
    )

    # ── Models ────────────────────────────────────────────────────────────────
    edge_attn   = EdgeAttention(cfg["model"]).to(device)
    hiding_net  = HidingNet(cfg["model"]).to(device)
    reveal_net  = RevealingNet(cfg["model"]).to(device)
    discriminator = Discriminator(cfg["model"]).to(device)

    # ── Losses ────────────────────────────────────────────────────────────────
    hiding_loss_fn  = HidingLoss(cfg["loss"]).to(device)
    reveal_loss_fn  = RevealingLoss(cfg["loss"]).to(device)
    disc_loss_fn    = DiscriminatorLoss().to(device)

    # ── Attack layer ──────────────────────────────────────────────────────────
    attack_layer = AttackLayer(cfg["attacks"])

    # ── Optimisers ────────────────────────────────────────────────────────────
    opt_cfg = cfg["optimizer"]
    steg_params = (
        list(edge_attn.parameters())
        + list(hiding_net.parameters())
        + list(reveal_net.parameters())
    )
    optimizer_steg = torch.optim.Adam(
        steg_params, lr=opt_cfg["lr"],
        betas=tuple(opt_cfg["betas"]), weight_decay=opt_cfg["weight_decay"],
    )
    optimizer_disc = torch.optim.Adam(
        discriminator.parameters(), lr=opt_cfg["lr"],
        betas=tuple(opt_cfg["betas"]), weight_decay=opt_cfg["weight_decay"],
    )

    sch_cfg = cfg["scheduler"]
    scheduler_steg = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_steg, T_max=sch_cfg["T_max"], eta_min=sch_cfg["eta_min"],
    )
    scheduler_disc = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_disc, T_max=sch_cfg["T_max"], eta_min=sch_cfg["eta_min"],
    )

    scaler = GradScaler(enabled=cfg["training"]["mixed_precision"])

    # ── Resume ────────────────────────────────────────────────────────────────
    start_epoch = 0
    best_psnr = 0.0
    if args.resume:
        start_epoch, best_psnr = load_checkpoint(
            Path(args.resume),
            {"edge_attn": edge_attn, "hiding": hiding_net,
             "reveal": reveal_net, "disc": discriminator},
            {"steg": optimizer_steg, "disc": optimizer_disc},
        )
        print(f"Resumed from epoch {start_epoch}, best PSNR {best_psnr:.2f}")

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        edge_attn.train(); hiding_net.train()
        reveal_net.train(); discriminator.train()

        t0 = time.time()
        for step, (cover, secret) in enumerate(train_loader):
            cover, secret = cover.to(device), secret.to(device)

            # ── Steganography forward ──────────────────────────────────────
            with autocast(enabled=cfg["training"]["mixed_precision"]):
                edge_feat   = edge_attn(cover)
                stego       = hiding_net(cover, secret, edge_feat)
                stego_att   = attack_layer(stego)
                secret_hat  = reveal_net(stego_att)

                loss_h = hiding_loss_fn(stego, cover, edge_feat)
                loss_r = reveal_loss_fn(secret_hat, secret)
                fake_pred   = discriminator(stego.detach())
                loss_adv_g  = -fake_pred.mean()           # generator term
                loss_total  = loss_h + loss_r + cfg["loss"]["lambda_adv"] * loss_adv_g

            optimizer_steg.zero_grad()
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer_steg)
            nn.utils.clip_grad_norm_(steg_params, cfg["training"]["gradient_clip"])
            scaler.step(optimizer_steg)

            # ── Discriminator ─────────────────────────────────────────────
            with autocast(enabled=cfg["training"]["mixed_precision"]):
                real_pred = discriminator(cover)
                fake_pred = discriminator(stego.detach())
                loss_disc  = disc_loss_fn(real_pred, fake_pred)

            optimizer_disc.zero_grad()
            scaler.scale(loss_disc).backward()
            scaler.step(optimizer_disc)
            scaler.update()

            if step % cfg["training"]["log_interval"] == 0:
                print(
                    f"Epoch [{epoch+1}/{cfg['training']['epochs']}] "
                    f"Step [{step}/{len(train_loader)}] "
                    f"L_hide={loss_h.item():.4f} L_rev={loss_r.item():.4f} "
                    f"L_disc={loss_disc.item():.4f}"
                )

        scheduler_steg.step()
        scheduler_disc.step()

        # ── Validation ────────────────────────────────────────────────────
        val_psnr = _validate(
            val_loader, edge_attn, hiding_net, reveal_net, device,
            cfg, attack_layer,
        )
        print(f"  → val PSNR (stego): {val_psnr:.2f} dB  [{time.time()-t0:.1f}s]")

        if (epoch + 1) % cfg["training"]["save_interval"] == 0 or val_psnr > best_psnr:
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                tag = "best"
            else:
                tag = f"epoch{epoch+1:04d}"
            save_checkpoint(
                {
                    "epoch": epoch + 1,
                    "best_psnr": best_psnr,
                    "models": {
                        "edge_attn": edge_attn.state_dict(),
                        "hiding": hiding_net.state_dict(),
                        "reveal": reveal_net.state_dict(),
                        "disc": discriminator.state_dict(),
                    },
                    "optimizers": {
                        "steg": optimizer_steg.state_dict(),
                        "disc": optimizer_disc.state_dict(),
                    },
                },
                Path(cfg["training"]["checkpoint_dir"]) / f"{tag}.pth",
            )

    print("Training complete.")


@torch.no_grad()
def _validate(loader, edge_attn, hiding_net, reveal_net, device, cfg, attack_layer):
    edge_attn.eval(); hiding_net.eval(); reveal_net.eval()
    psnr_vals = []
    for cover, secret in loader:
        cover, secret = cover.to(device), secret.to(device)
        edge_feat  = edge_attn(cover)
        stego      = hiding_net(cover, secret, edge_feat)
        psnr_vals.append(compute_psnr(stego, cover, max_val=cfg["evaluation"]["psnr_max_val"]))
    return float(np.mean(psnr_vals))


if __name__ == "__main__":
    main()
