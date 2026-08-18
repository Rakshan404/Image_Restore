#!/usr/bin/env python3
"""
run.py — standalone evaluation entry point (self-contained, no local
imports beyond this file + the weights in models/).

Usage:
    python run.py <input-dir> <output-dir>

Reads every .npy file in <input-dir>, restores it, writes a same-named
.npy file to <output-dir> (created automatically). No internet, no API
keys, no user interaction, no manual config required.
"""

import os
import sys
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WEIGHTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "models", "best.pth")
SCALE = 2  # fixed upsampling factor: 128->256 or 256->512


class DenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.lrelu(self.conv3(torch.cat([x, x1, x2], 1)))
        x4 = self.lrelu(self.conv4(torch.cat([x, x1, x2, x3], 1)))
        x5 = self.conv5(torch.cat([x, x1, x2, x3, x4], 1))
        return x + 0.2 * x5


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.db1 = DenseBlock(nf, gc)
        self.db2 = DenseBlock(nf, gc)
        self.db3 = DenseBlock(nf, gc)

    def forward(self, x):
        out = self.db1(x)
        out = self.db2(out)
        out = self.db3(out)
        return x + 0.2 * out


class RestorationNet(nn.Module):
    def __init__(self, nf=64, nb=8, gc=32, scale=2):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(1, nf, 3, 1, 1)
        self.trunk = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)
        self.upconv = nn.Conv2d(nf, nf * (scale ** 2), 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(scale)
        self.hr_conv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.hr_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 1, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        trunk_out = self.trunk_conv(self.trunk(feat))
        feat = feat + trunk_out
        up = self.lrelu(self.pixel_shuffle(self.upconv(feat)))
        up = self.lrelu(self.hr_conv1(up))
        up = self.lrelu(self.hr_conv2(up))
        residual = self.conv_last(up)
        base = F.interpolate(x, scale_factor=self.scale, mode='bicubic',
                              align_corners=False)
        return base + residual


def load_npy_as_tensor(path, device):
    """
    NORMALIZATION NOTE: trained on images scaled to [0, 1] (degraded inputs
    may slightly exceed that range due to speckle noise, matching the
    problem statement). Auto-detects integer vs float dtype and rescales
    accordingly. If KLA's real files use a different convention, adjust
    only this function.
    """
    raw = np.load(path, allow_pickle=False)
    arr = raw

    had_channel_dim = False
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
            had_channel_dim = True
        elif arr.shape[-1] == 3:
            arr = arr.mean(axis=-1)
            had_channel_dim = True

    if np.issubdtype(raw.dtype, np.integer):
        max_val = np.iinfo(raw.dtype).max
        arr = arr.astype(np.float32) / float(max_val)
    else:
        arr = arr.astype(np.float32)
        if arr.max() > 2.0:
            arr = arr / 255.0
        # else: already float, roughly in [0,1] (allowing noise overshoot)

    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
    return tensor, had_channel_dim


def tensor_to_npy(tensor, had_channel_dim):
    out = tensor.squeeze(0).squeeze(0).detach().cpu().numpy()
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    if had_channel_dim:
        out = out[..., np.newaxis]
    return out


def load_model(device):
    if not os.path.isfile(WEIGHTS_PATH):
        raise FileNotFoundError(
            f"Model weights not found at {WEIGHTS_PATH}. Make sure "
            f"models/best.pth is present in the submission folder."
        )
    ckpt = torch.load(WEIGHTS_PATH, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cfg = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    model = RestorationNet(
        nf=cfg.get("nf", 64),
        nb=cfg.get("nb", 8),
        scale=cfg.get("scale", SCALE),
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main():
    if len(sys.argv) != 3:
        print("Usage: python run.py <input-dir> <output-dir>")
        sys.exit(1)

    input_dir, output_dir = sys.argv[1], sys.argv[2]
    os.makedirs(output_dir, exist_ok=True)

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(f"Using device: {device}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    model = load_model(device)

    files = sorted(glob.glob(os.path.join(input_dir, "*.npy")))
    if not files:
        print(f"No .npy files found in {input_dir}")
        return

    print(f"Found {len(files)} input files. Running inference...")
    with torch.no_grad():
        for path in files:
            fname = os.path.basename(path)
            tensor, had_channel_dim = load_npy_as_tensor(path, device)
            out_tensor = model(tensor)
            out_arr = tensor_to_npy(out_tensor, had_channel_dim)
            np.save(os.path.join(output_dir, fname), out_arr)

    print(f"Done. Restored outputs written to {output_dir}")


if __name__ == "__main__":
    main()
