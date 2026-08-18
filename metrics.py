"""
metrics.py
==========
Evaluation metrics reported during validation — NOT used for backprop
(that's losses.py). These are the numbers you'd quote to KLA as your
model's headline performance.

PSNR (Peak Signal-to-Noise Ratio): standard pixel-fidelity metric, in dB,
higher is better. Sensitive to pixel-value accuracy.

SSIM (Structural Similarity): 0-1, higher is better. Correlates better with
perceived quality than PSNR because it accounts for local structure rather
than raw pixel differences.

Both are computed with predictions/targets clamped to [0, 1] first, since
that's the valid range for a clean image (the model's raw output may
slightly exceed this before clamping).
"""

import torch
from losses import SSIMLoss

_ssim_module = None


def psnr(pred, target, max_val=1.0):
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return 100.0
    return (20 * torch.log10(torch.tensor(max_val)) - 10 * torch.log10(mse)).item()


def ssim(pred, target):
    global _ssim_module
    if _ssim_module is None or _ssim_module.window.device != pred.device:
        _ssim_module = SSIMLoss().to(pred.device)
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    with torch.no_grad():
        return 1 - _ssim_module(pred, target).item()
