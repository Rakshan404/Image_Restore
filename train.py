"""
train.py
========
Main training loop. Run this from the command line, e.g.:

    python train.py \
        --gt_dir data/Data-public/train/GT \
        --lr_dir data/Data-public/train/NoisyLR \
        --epochs 100 \
        --batch_size 16 \
        --scale 2 \
        --crop_size 128

See the bottom of this file (argparse section) for every available option.

What happens each epoch:
  1. Loop over training batches: forward pass, compute loss, backprop.
  2. At the end of the epoch, run on the full validation set (no crops,
     no augmentation) and compute PSNR/SSIM.
  3. Save a checkpoint every `--save_every` epochs, and separately save
     the single best checkpoint by validation PSNR so far.

Mixed precision (AMP) is used automatically if a CUDA GPU is available —
this roughly halves memory use and speeds up training on modern GPUs with
no accuracy cost, at essentially no code complexity cost.
"""

import os
import argparse
import time

import torch
from torch.utils.data import DataLoader

from model import build_model
from dataset import PairedNpyDataset, split_dataset
from losses import RestorationLoss
from metrics import psnr, ssim


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_dir", type=str, default="data/Data-public/train/GT",
                    help="Folder of ground-truth .npy files.")
    p.add_argument("--lr_dir", type=str, default="data/Data-public/train/NoisyLR",
                    help="Folder of degraded .npy files, filenames matching gt_dir.")
    p.add_argument("--val_ratio", type=float, default=0.1,
                    help="Fraction of train data held out for validation "
                         "(KLA didn't provide a separate val split, so we "
                         "carve one out ourselves -- see dataset.py).")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints")
    p.add_argument("--scale", type=int, default=2,
                    help="Upsampling factor. 2 covers both 128->256 and "
                         "256->512 since both are 2x.")
    p.add_argument("--crop_size", type=int, default=128,
                    help="Ground-truth-resolution crop size used for "
                         "training patches.")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--num_workers", type=int, default=2)#4
    p.add_argument("--nf", type=int, default=64, help="Feature channels.")
    p.add_argument("--nb", type=int, default=8, help="Number of RRDB blocks.")
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--resume", type=str, default=None,
                    help="Path to a checkpoint .pth to resume from.")
    return p.parse_args()


def main():
    args = get_args()
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(f"Using device: {device}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    # ---- Data ----
    # KLA gave us one labeled split, so we carve out a val set ourselves
    # (fixed seed => reproducible across runs/resumes).
    train_files, val_files = split_dataset(
        args.gt_dir, args.lr_dir, val_ratio=args.val_ratio, seed=42)

    train_ds = PairedNpyDataset(
        gt_dir=args.gt_dir, lr_dir=args.lr_dir, file_list=train_files,
        scale=args.scale, crop_size=args.crop_size, train=True,
    )
    val_ds = PairedNpyDataset(
        gt_dir=args.gt_dir, lr_dir=args.lr_dir, file_list=val_files,
        scale=args.scale, crop_size=args.crop_size, train=False,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                               shuffle=True, num_workers=args.num_workers,
                               pin_memory=False, drop_last=True)
    # batch_size=1 for validation since full images may vary in size
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                             num_workers=args.num_workers, pin_memory=False)
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    # ---- Model / optimizer / loss ----
    model = build_model(nf=args.nf, nb=args.nb, scale=args.scale).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                   betas=(0.9, 0.99), weight_decay=1e-5)
    # Cosine schedule: LR smoothly decays to ~0 over training, which tends
    # to give a better-converged final model than a fixed LR.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)

    # criterion = RestorationLoss(w_l1=1.0, w_grad=0.5, w_ssim=0.2)
    criterion = RestorationLoss(w_l1=1.0, w_grad=0.5, w_ssim=0.2).to(device)
    start_epoch = 0
    best_psnr = 0.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_psnr = ckpt.get("best_psnr", 0.0)
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    # use_amp = device.type == "cuda"
    # scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    # use_amp = False
    # scaler = torch.cuda.amp.GradScaler(enabled=False)

    # ---- Training loop ----
    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0

        for i, (lr_img, hr_img) in enumerate(train_loader):
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            # with torch.cuda.amp.autocast(enabled=use_amp):
            #     pred = model(lr_img)
            #     loss, parts = criterion(pred, hr_img)

            # scaler.scale(loss).backward()
            # scaler.step(optimizer)
            # scaler.update()
            pred = model(lr_img)
            loss, parts = criterion(pred, hr_img)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if (i + 1) % 50 == 0:
                print(f"  epoch {epoch} [{i+1}/{len(train_loader)}] "
                      f"loss={loss.item():.4f} "
                      f"(l1={parts['l1']:.4f} grad={parts['grad']:.4f} "
                      f"ssim={parts['ssim']:.4f})")

        scheduler.step()
        avg_loss = running_loss / len(train_loader)

        # ---- Validation ----
        model.eval()
        val_psnr, val_ssim = 0.0, 0.0
        with torch.no_grad():
            for lr_img, hr_img in val_loader:
                lr_img = lr_img.to(device)
                hr_img = hr_img.to(device)
                pred = model(lr_img)
                val_psnr += psnr(pred, hr_img)
                val_ssim += ssim(pred, hr_img)
        val_psnr /= len(val_loader)
        val_ssim /= len(val_loader)

        dt = time.time() - t0
        print(f"Epoch {epoch} done in {dt:.1f}s | train_loss={avg_loss:.4f} "
              f"| val_PSNR={val_psnr:.2f}dB | val_SSIM={val_ssim:.4f} "
              f"| lr={scheduler.get_last_lr()[0]:.2e}")

        # ---- Checkpointing ----
        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_psnr": best_psnr,
            "args": vars(args),
        }
        if (epoch + 1) % args.save_every == 0:
            torch.save(ckpt, os.path.join(args.ckpt_dir, f"epoch_{epoch}.pth"))

        if val_psnr > best_psnr:
            best_psnr = val_psnr
            ckpt["best_psnr"] = best_psnr
            torch.save(ckpt, os.path.join(args.ckpt_dir, "best.pth"))
            print(f"  -> New best model saved (PSNR={best_psnr:.2f}dB)")

        torch.save(ckpt, os.path.join(args.ckpt_dir, "last.pth"))

    print("Training complete.")


if __name__ == "__main__":
    main()
