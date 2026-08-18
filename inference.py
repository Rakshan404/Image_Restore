"""
inference.py
============
Run the trained model on new (degraded) images and save restored outputs.
Also reports per-image inference time, since speed is part of your
evaluation criteria.

Usage:
    # single image
    python inference.py --ckpt checkpoints/best.pth \
        --input path/to/degraded.png --output restored.png

    # whole folder
    python inference.py --ckpt checkpoints/best.pth \
        --input path/to/degraded_folder/ --output_dir restored_folder/

    # also export a TorchScript version for deployment / benchmarking
    python inference.py --ckpt checkpoints/best.pth --export_torchscript model.pt
"""

import os
import glob
import argparse
import time

import numpy as np
from PIL import Image
import torch

from model import build_model


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    args = ckpt.get("args", {})
    model = build_model(
        nf=args.get("nf", 64),
        nb=args.get("nb", 8),
        scale=args.get("scale", 2),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def restore_image(model, img_path, device):
    img = Image.open(img_path).convert("L")
    arr = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)

    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.time()
    with torch.no_grad():
        out = model(tensor)
    torch.cuda.synchronize() if device.type == "cuda" else None
    dt = time.time() - t0

    out = out.clamp(0, 1).squeeze().cpu().numpy()
    out_img = Image.fromarray((out * 255).astype(np.uint8))
    return out_img, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--input", type=str, help="Single image path or a folder.")
    p.add_argument("--output", type=str, help="Output path (single image mode).")
    p.add_argument("--output_dir", type=str, help="Output folder (batch mode).")
    p.add_argument("--export_torchscript", type=str, default=None,
                    help="If set, also save a TorchScript .pt file here for "
                         "fast/portable deployment.")
    args = p.parse_args()

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # print(f"Using device: {device}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = load_model(args.ckpt, device)

    if args.export_torchscript:
        # TorchScript compiles the model graph ahead of time, which removes
        # Python overhead per call — useful if inference will run inside a
        # non-Python pipeline, and generally squeezes out extra speed.
        example = torch.randn(1, 1, 128, 128).to(device)
        traced = torch.jit.trace(model, example)
        traced.save(args.export_torchscript)
        print(f"Saved TorchScript model to {args.export_torchscript}")

    if args.input is None:
        return

    if os.path.isdir(args.input):
        assert args.output_dir, "--output_dir required when --input is a folder"
        os.makedirs(args.output_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(args.input, "*")))
        times = []
        for f in files:
            out_img, dt = restore_image(model, f, device)
            out_img.save(os.path.join(args.output_dir, os.path.basename(f)))
            times.append(dt)
            print(f"{os.path.basename(f)}: {dt*1000:.1f} ms")
        print(f"\nProcessed {len(files)} images. "
              f"Avg: {np.mean(times)*1000:.1f} ms | "
              f"Max: {np.max(times)*1000:.1f} ms")
    else:
        assert args.output, "--output required when --input is a single file"
        out_img, dt = restore_image(model, args.input, device)
        out_img.save(args.output)
        print(f"Restored image saved to {args.output} ({dt*1000:.1f} ms)")


if __name__ == "__main__":
    main()
