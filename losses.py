"""
losses.py
=========
The training objective. What we optimize directly determines what the model
learns to prioritize, so this deserves as much attention as the architecture.

We combine three terms:

1. L1 loss (mean absolute error) — the main fidelity term. We use L1 rather
   than L2/MSE because L2 penalizes large errors quadratically, which pushes
   the network toward "safe," blurry, averaged predictions (classic MSE
   over-smoothing). L1 is more robust to the noisy pixels/outliers your
   speckle noise creates and tends to preserve sharper edges.

2. Gradient (edge) loss — computes image gradients (Sobel-style) on both
   prediction and ground truth, and penalizes the difference. This directly
   targets your requirement "restore edge sharpness ... without ringing":
   it rewards the model for getting edges in the right place and strength,
   which L1 alone under-weights (edges are a small fraction of pixels).

3. SSIM loss — Structural Similarity. Rewards preserving local structure
   (luminance, contrast, and structure patterns) rather than just per-pixel
   values. Helps overall perceptual/structural fidelity without the
   hallucination risk of a perceptual (VGG) or adversarial (GAN) loss.

No GAN loss — see model.py docstring for why (hallucination risk in a
defect-inspection context).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientLoss(nn.Module):
    """L1 distance between Sobel gradients of prediction and target."""
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = sobel_x.transpose(2, 3)
        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

    def _gradient_mag(self, x):
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    def forward(self, pred, target):
        return F.l1_loss(self._gradient_mag(pred), self._gradient_mag(target))


class SSIMLoss(nn.Module):
    """
    1 - SSIM, computed with a Gaussian window, single-channel images.
    Implemented directly (no external dependency) so this project has no
    extra install requirements beyond torch/numpy/pillow.
    """
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = (g / g.sum()).unsqueeze(0)
        window = g.t() @ g  # outer product -> 2D Gaussian window
        self.register_buffer("window", window.unsqueeze(0).unsqueeze(0))
        self.window_size = window_size

    def forward(self, pred, target):
        pad = self.window_size // 2
        mu_p = F.conv2d(pred, self.window, padding=pad)
        mu_t = F.conv2d(target, self.window, padding=pad)
        mu_p_sq, mu_t_sq, mu_pt = mu_p ** 2, mu_t ** 2, mu_p * mu_t

        sigma_p_sq = F.conv2d(pred * pred, self.window, padding=pad) - mu_p_sq
        sigma_t_sq = F.conv2d(target * target, self.window, padding=pad) - mu_t_sq
        sigma_pt = F.conv2d(pred * target, self.window, padding=pad) - mu_pt

        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu_pt + c1) * (2 * sigma_pt + c2)) / \
                   ((mu_p_sq + mu_t_sq + c1) * (sigma_p_sq + sigma_t_sq + c2))
        return 1 - ssim_map.mean()


class RestorationLoss(nn.Module):
    """Weighted sum of the three terms above. Weights are a reasonable
    starting point — see README for tuning guidance."""
    def __init__(self, w_l1=1.0, w_grad=0.5, w_ssim=0.2):
        super().__init__()
        self.w_l1, self.w_grad, self.w_ssim = w_l1, w_grad, w_ssim
        self.grad_loss = GradientLoss()
        self.ssim_loss = SSIMLoss()

    def forward(self, pred, target):
        l1 = F.l1_loss(pred, target)
        grad = self.grad_loss(pred, target)
        ssim = self.ssim_loss(pred, target)
        total = self.w_l1 * l1 + self.w_grad * grad + self.w_ssim * ssim
        # Return components too, so train.py can log them separately —
        # useful for diagnosing e.g. "edges are fine but structure is off."
        return total, {"l1": l1.item(), "grad": grad.item(), "ssim": ssim.item()}
