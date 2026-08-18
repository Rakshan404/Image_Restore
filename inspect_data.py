"""
inspect_data.py
================
Run this LOCALLY (I can't see your actual dataset files) to answer the
questions that determine how dataset.py / run.py need to be configured:

  1. What dtype/value range are the .npy files? (uint8? float 0-1? float 0-255?)
  2. What resolution are GT vs NoisyLR files? Confirms the 2x scale assumption.
  3. Does data/Data-public/NoisyLR relate to data/Data-public/train/NoisyLR?
     (same files? a superset? a different split entirely?)

Usage:
    python inspect_data.py
(run from the project root, or edit DATA_ROOT below if your path differs)

Paste the full printed output back to me and I'll finalize dataset.py and
run.py's normalization logic to match exactly instead of guessing.
"""

import os
import glob
import numpy as np

DATA_ROOT = "data/Data-public"


def describe_npy(path):
    arr = np.load(path, allow_pickle=False)
    return {
        "shape": arr.shape,
        "dtype": str(arr.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
    }


def list_folder(path):
    return sorted(glob.glob(os.path.join(path, "*.npy")))


def main():
    print(f"Inspecting: {DATA_ROOT}\n")

    gt_dir = os.path.join(DATA_ROOT, "train", "GT")
    lr_train_dir = os.path.join(DATA_ROOT, "train", "NoisyLR")
    lr_top_dir = os.path.join(DATA_ROOT, "NoisyLR")

    for name, d in [("train/GT", gt_dir),
                     ("train/NoisyLR", lr_train_dir),
                     ("top-level NoisyLR", lr_top_dir)]:
        if not os.path.isdir(d):
            print(f"[{name}] folder not found at {d} -- adjust DATA_ROOT/paths")
            continue
        files = list_folder(d)
        print(f"[{name}] {len(files)} .npy files at {d}")
        if files:
            info = describe_npy(files[0])
            print(f"    sample file: {os.path.basename(files[0])}")
            print(f"    shape={info['shape']} dtype={info['dtype']} "
                  f"min={info['min']:.4f} max={info['max']:.4f} mean={info['mean']:.4f}")
        print()

    # Check filename overlap between the two NoisyLR folders
    gt_files = {os.path.basename(f) for f in list_folder(gt_dir)}
    lr_train_files = {os.path.basename(f) for f in list_folder(lr_train_dir)}
    lr_top_files = {os.path.basename(f) for f in list_folder(lr_top_dir)}

    print("--- Filename relationship checks ---")
    print(f"train/GT vs train/NoisyLR: same filenames? "
          f"{gt_files == lr_train_files} "
          f"(GT count={len(gt_files)}, NoisyLR count={len(lr_train_files)})")

    overlap = lr_top_files & lr_train_files
    print(f"top-level NoisyLR vs train/NoisyLR: "
          f"{len(overlap)} filenames in common out of "
          f"{len(lr_top_files)} (top) / {len(lr_train_files)} (train)")

    only_top = lr_top_files - lr_train_files
    only_train = lr_train_files - lr_top_files
    print(f"  files ONLY in top-level NoisyLR: {len(only_top)}")
    print(f"  files ONLY in train/NoisyLR:     {len(only_train)}")
    if only_top:
        print(f"  example only-in-top filename: {sorted(only_top)[0]}")

    # Does top-level NoisyLR have a matching GT anywhere?
    print(f"\ntop-level NoisyLR files that DON'T have a matching file in "
          f"train/GT: {len(lr_top_files - gt_files)} "
          f"(if this is close to {len(lr_top_files)}, top-level NoisyLR is "
          f"likely an unlabeled/test set with no ground truth provided)")


if __name__ == "__main__":
    main()
