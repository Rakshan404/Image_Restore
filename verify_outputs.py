"""
verify_outputs.py
==================
Sanity-checks and accuracy-checks your model's restored outputs.

Two modes:

1. FORMAT CHECK (always runs) — confirms every output file satisfies the
   submission checklist: correct shape, correct value range, no NaN/Inf,
   one output per input, matching filenames.

2. ACCURACY CHECK (runs only if you pass --gt_dir) — if you have ground
   truth images for the images you restored (e.g. your own held-out val
   set, saved as .npy in the same convention), computes PSNR/SSIM between
   each restored output and its ground truth, and reports the average.
   This is how you numerically verify "is it accurate" rather than just
   "did it run."

Usage:
    # format check only (e.g. on real KLA test set with no GT available)
    python verify_outputs.py --input_dir data/val/degraded_npy \
        --output_dir test_outputs

    # format + accuracy check (when you have matching ground truth)
    python verify_outputs.py --input_dir data/val/degraded_npy \
        --output_dir test_outputs --gt_dir data/val/ground_truth_npy
"""

import os
import glob
import argparse

import numpy as np


def psnr(pred, target, max_val=1.0):
    pred = np.clip(pred, 0, 1)
    target = np.clip(target, 0, 1)
    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(max_val) - 10 * np.log10(mse)


def simple_ssim(pred, target, C1=0.01 ** 2, C2=0.03 ** 2):
    # Lightweight global SSIM (not windowed) — good enough as a rough
    # sanity number here; for publication-grade SSIM use the windowed
    # version in metrics.py from the training project.
    pred = np.clip(pred, 0, 1).astype(np.float64)
    target = np.clip(target, 0, 1).astype(np.float64)
    mu_p, mu_t = pred.mean(), target.mean()
    var_p, var_t = pred.var(), target.var()
    cov = ((pred - mu_p) * (target - mu_t)).mean()
    return ((2 * mu_p * mu_t + C1) * (2 * cov + C2)) / \
           ((mu_p ** 2 + mu_t ** 2 + C1) * (var_p + var_t + C2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True, help="Original input .npy files.")
    p.add_argument("--output_dir", required=True, help="Model's restored .npy files.")
    p.add_argument("--gt_dir", default=None,
                    help="Optional ground truth .npy files, same filenames "
                         "as input_dir, for computing PSNR/SSIM.")
    args = p.parse_args()

    input_files = sorted(glob.glob(os.path.join(args.input_dir, "*.npy")))
    assert input_files, f"No .npy files found in {args.input_dir}"

    print(f"Checking {len(input_files)} outputs against submission format rules...\n")

    n_ok = 0
    problems = []

    for in_path in input_files:
        fname = os.path.basename(in_path)
        out_path = os.path.join(args.output_dir, fname)

        if not os.path.isfile(out_path):
            problems.append(f"{fname}: MISSING output file")
            continue

        arr = np.load(out_path, allow_pickle=False)

        if arr.ndim == 3 and arr.shape[-1] == 1:
            check_arr = arr[..., 0]
        elif arr.ndim == 2:
            check_arr = arr
        else:
            problems.append(f"{fname}: bad shape {arr.shape}, expected (H,W) or (H,W,1)")
            continue

        if np.isnan(arr).any():
            problems.append(f"{fname}: contains NaN")
            continue
        if np.isinf(arr).any():
            problems.append(f"{fname}: contains Inf")
            continue
        if arr.min() < -1e-6 or arr.max() > 1 + 1e-6:
            problems.append(f"{fname}: values out of [0,1] range "
                             f"(min={arr.min():.4f}, max={arr.max():.4f})")
            continue

        n_ok += 1

    print(f"Format check: {n_ok}/{len(input_files)} outputs pass all checks.")
    if problems:
        print(f"\n{len(problems)} problem(s) found:")
        for msg in problems[:30]:
            print(f"  - {msg}")
        if len(problems) > 30:
            print(f"  ... and {len(problems) - 30} more")
    else:
        print("No format problems found. ✅")

    # ---- Accuracy check (optional) ----
    if args.gt_dir:
        print(f"\nRunning accuracy check against ground truth in {args.gt_dir}...\n")
        psnrs, ssims = [], []
        for in_path in input_files:
            fname = os.path.basename(in_path)
            out_path = os.path.join(args.output_dir, fname)
            gt_path = os.path.join(args.gt_dir, fname)
            if not (os.path.isfile(out_path) and os.path.isfile(gt_path)):
                continue

            pred = np.load(out_path, allow_pickle=False).astype(np.float32)
            gt = np.load(gt_path, allow_pickle=False).astype(np.float32)
            if pred.ndim == 3:
                pred = pred[..., 0]
            if gt.ndim == 3:
                gt = gt[..., 0]
            if gt.max() > 2.0:  # gt saved as 0-255 rather than 0-1
                gt = gt / 255.0

            if pred.shape != gt.shape:
                print(f"  {fname}: shape mismatch pred={pred.shape} gt={gt.shape}, skipping")
                continue

            psnrs.append(psnr(pred, gt))
            ssims.append(simple_ssim(pred, gt))

        if psnrs:
            print(f"Average PSNR: {np.mean(psnrs):.2f} dB  (higher is better, "
                  f"typically >30dB is good, >35dB is strong)")
            print(f"Average SSIM: {np.mean(ssims):.4f}  (0-1, higher is better, "
                  f">0.9 is strong structural fidelity)")
            print(f"Worst PSNR:  {np.min(psnrs):.2f} dB  <- inspect this file if it's much "
                  f"lower than the average, may indicate a failure case")
        else:
            print("No matching (output, ground_truth) pairs found to compare.")


if __name__ == "__main__":
    main()
