"""
dataset.py
==========
Loads paired (degraded, ground_truth) .npy arrays and prepares them for
training.

UPDATED for KLA's actual folder layout:

    data/Data-public/
        train/
            GT/          <- e.g. 0001.npy, 0002.npy, ...  (256x256 or 512x512)
            NoisyLR/     <- e.g. 0001.npy, 0002.npy, ...  (128x128 or 256x256)
        NoisyLR/         <- top-level folder, relationship to train/NoisyLR
                            TBD -- run inspect_data.py and see notes below

KLA only provided ONE labeled split (train/GT + train/NoisyLR paired data).
There is no separate val/ folder from them, so we hold out part of
train/ ourselves for validation -- see `split_dataset()` below. This is
standard practice: you always want *some* data your model never trains on
to get an honest accuracy readout, even if the organizer didn't hand you
a pre-made split.

The top-level `Data-public/NoisyLR/` folder is very likely either:
  (a) a second copy/superset of train/NoisyLR (nothing new), or
  (b) an unlabeled set (no matching GT) meant for later out-of-distribution
      testing, or
  (c) something else specific to KLA's release.
`inspect_data.py` checks filename overlap to tell you which case you're in
-- run it and paste me the output; nothing here needs the answer to start
training on train/GT + train/NoisyLR, which is unambiguous.
"""

import os
import glob
import random

import numpy as np
import torch
from torch.utils.data import Dataset


def _list_npy(folder):
    return sorted(glob.glob(os.path.join(folder, "*.npy")))


def _load_npy_normalized(path):
    """
    Loads one .npy file and returns a float32 2D array normalized toward
    [0, 1] (degraded/noisy arrays may slightly exceed this range, which is
    expected and left as-is -- see the problem statement's note on speckle
    noise pushing values out of range).

    Auto-detects the on-disk convention:
      - integer dtype  -> divide by the dtype's max (e.g. uint8 -> /255)
      - float dtype, max > 2.0 -> assume 0-255 scale, divide by 255
      - float dtype, already ~[0,1] -> used as-is

    If inspect_data.py shows this guess is wrong for your files (e.g.
    16-bit with a different max, or a min/max normalization per-image was
    already applied by KLA), tell me the actual dtype/range and this
    function is the only place that needs to change.
    """
    raw = np.load(path, allow_pickle=False)
    arr = raw

    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[-1] == 3:
            arr = arr.mean(axis=-1)

    if np.issubdtype(raw.dtype, np.integer):
        max_val = np.iinfo(raw.dtype).max
        arr = arr.astype(np.float32) / float(max_val)
    else:
        arr = arr.astype(np.float32)
        if arr.max() > 2.0:
            arr = arr / 255.0

    return arr


def split_dataset(gt_dir, lr_dir, val_ratio=0.1, seed=42):
    """
    Since KLA gave us one 'train' split, we carve out val_ratio of it
    ourselves for validation, using a fixed seed so the split is
    reproducible across runs (important -- you don't want your val PSNR
    numbers jumping around because a different random subset got used).

    Returns (train_filenames, val_filenames) -- basenames only, shared
    between GT and NoisyLR since they're paired 1:1 by filename.
    """
    gt_files = {os.path.basename(f) for f in _list_npy(gt_dir)}
    lr_files = {os.path.basename(f) for f in _list_npy(lr_dir)}
    common = sorted(gt_files & lr_files)

    missing_gt = lr_files - gt_files
    missing_lr = gt_files - lr_files
    if missing_gt or missing_lr:
        print(f"WARNING: {len(missing_gt)} NoisyLR files have no matching "
              f"GT file, and {len(missing_lr)} GT files have no matching "
              f"NoisyLR file. These are excluded from the split. Run "
              f"inspect_data.py if this number is large and unexpected.")

    rng = random.Random(seed)
    shuffled = common[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio))
    val_files = sorted(shuffled[:n_val])
    train_files = sorted(shuffled[n_val:])
    return train_files, val_files


class PairedNpyDataset(Dataset):
    """
    Returns (degraded_tensor, ground_truth_tensor) pairs from .npy files.

    file_list: list of basenames (e.g. from split_dataset()) to restrict
    this dataset instance to -- lets one physical folder serve both the
    train and val PairedNpyDataset instances without copying any files.
    """

    def __init__(self, gt_dir, lr_dir, file_list, scale=2, crop_size=128,
                 train=True):
        self.gt_dir = gt_dir
        self.lr_dir = lr_dir
        self.files = file_list
        self.scale = scale
        self.crop_size = crop_size
        self.train = train
        assert len(self.files) > 0, "Empty file list passed to PairedNpyDataset"

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        lr = _load_npy_normalized(os.path.join(self.lr_dir, fname))
        hr = _load_npy_normalized(os.path.join(self.gt_dir, fname))

        assert hr.shape[0] == lr.shape[0] * self.scale and \
               hr.shape[1] == lr.shape[1] * self.scale, (
            f"Resolution mismatch for {fname}: degraded {lr.shape}, "
            f"ground truth {hr.shape}, expected exactly {self.scale}x. "
            f"Run inspect_data.py to confirm actual resolutions -- your "
            f"--scale argument may need to change."
        )

        if self.train:
            lr, hr = self._random_crop(lr, hr)
            lr, hr = self._augment(lr, hr)

        lr_t = torch.from_numpy(lr.copy()).unsqueeze(0).float()
        hr_t = torch.from_numpy(hr.copy()).unsqueeze(0).float()
        return lr_t, hr_t

    def _random_crop(self, lr, hr):
        lr_crop = self.crop_size // self.scale
        h, w = lr.shape
        if h < lr_crop or w < lr_crop:
            return lr, hr
        top = random.randint(0, h - lr_crop)
        left = random.randint(0, w - lr_crop)
        lr_patch = lr[top:top + lr_crop, left:left + lr_crop]
        hr_patch = hr[top * self.scale:(top + lr_crop) * self.scale,
                       left * self.scale:(left + lr_crop) * self.scale]
        return lr_patch, hr_patch

    def _augment(self, lr, hr):
        if random.random() < 0.5:
            lr, hr = np.fliplr(lr), np.fliplr(hr)
        if random.random() < 0.5:
            lr, hr = np.flipud(lr), np.flipud(hr)
        k = random.randint(0, 3)
        if k:
            lr, hr = np.rot90(lr, k), np.rot90(hr, k)
        return lr, hr


if __name__ == "__main__":
    # Quick manual test:
    #   python dataset.py data/Data-public/train/GT data/Data-public/train/NoisyLR
    import sys
    gt_dir = sys.argv[1] if len(sys.argv) > 1 else "data/Data-public/train/GT"
    lr_dir = sys.argv[2] if len(sys.argv) > 2 else "data/Data-public/train/NoisyLR"

    train_files, val_files = split_dataset(gt_dir, lr_dir, val_ratio=0.1)
    print(f"Train files: {len(train_files)} | Val files: {len(val_files)}")

    ds = PairedNpyDataset(gt_dir, lr_dir, train_files, scale=2, crop_size=128, train=True)
    lr, hr = ds[0]
    print(f"LR patch: {tuple(lr.shape)}, range [{lr.min():.3f}, {lr.max():.3f}]")
    print(f"HR patch: {tuple(hr.shape)}, range [{hr.min():.3f}, {hr.max():.3f}]")
