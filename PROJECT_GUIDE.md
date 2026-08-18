# Project Structure & Workflow Guide

This is the master guide tying together the whole folder. Read this first.

```
chip_restoration_project/
├── data/                          <- YOUR UNZIPPED DATASET LIVES HERE
│   └── Data-public/
│       ├── NoisyLR/               <- top-level folder, role TBD (run inspect_data.py)
│       └── train/
│           ├── GT/                <- ground-truth .npy files (paired 1:1 by filename)
│           └── NoisyLR/           <- degraded .npy files
│
├── model.py                       <- network architecture
├── dataset.py                     <- .npy data loading + auto train/val split
├── losses.py                      <- training loss
├── metrics.py                     <- PSNR/SSIM for validation
├── train.py                       <- run this to train
├── inference.py                   <- run this to restore images (dev/testing use)
├── inspect_data.py                <- run this FIRST to confirm dtype/shape/folder roles
├── verify_outputs.py              <- run this to check accuracy of outputs
├── requirements.txt
├── README.md                      <- detailed dev setup/training instructions
│
├── checkpoints/                   <- training writes best.pth / last.pth here
│                                      (created automatically, don't create by hand)
│
├── test_outputs/                  <- scratch folder for inference.py / verify_outputs.py
│
└── submission/
    └── team_name/                 <- THIS is what you zip up / push to GitHub
        ├── run.py                 <- standalone eval script, KLA runs this exactly
        ├── requirements.txt
        ├── README.md
        └── models/
            └── best.pth           <- copy your trained checkpoint here before submitting
```

## 1. Where does the dataset zip go?

Unzip it so the contents land inside `data/`, i.e. `data/Data-public/train/GT/`,
`data/Data-public/train/NoisyLR/`, and `data/Data-public/NoisyLR/` should end
up populated with the ~3200 `.npy` files each, exactly matching your zip's
internal layout — no reorganizing needed, `dataset.py` and `inspect_data.py`
already point at this exact structure.

**Do not commit the dataset to git** (`.gitignore` excludes `data/`) — it's
large, provided separately by KLA, and the repo requirement only needs your
code + weights + a sample of restored outputs, not the whole dataset.

**Before training, run the inspector:**
```bash
python inspect_data.py
```
This answers three things we currently don't know for certain:
1. The exact dtype/value range of the `.npy` files (so `dataset.py`'s
   normalization is exact rather than an educated guess).
2. Whether GT vs NoisyLR resolutions actually follow the assumed 2x pattern.
3. **What the top-level `Data-public/NoisyLR/` folder actually is** — it
   checks filename overlap against `train/NoisyLR` to tell you whether it's
   a duplicate, a superset, or a genuinely separate unlabeled set (most
   likely: it's meant for a later OOD/test phase and intentionally has no
   matching GT provided).

Paste me the printed output and I'll tighten `dataset.py`'s normalization
logic to match exactly, and confirm what (if anything) to do with the
top-level `NoisyLR/` folder.

## 2. How to train

```bash
pip install -r requirements.txt

# sanity checks first
python model.py
python inspect_data.py
python dataset.py data/Data-public/train/GT data/Data-public/train/NoisyLR

# then the real run
python train.py \
    --gt_dir data/Data-public/train/GT \
    --lr_dir data/Data-public/train/NoisyLR \
    --epochs 100 --batch_size 16 --scale 2 --crop_size 128
```

KLA only gave you one labeled split — `train.py` automatically holds out
10% of it (`--val_ratio 0.1`, fixed random seed so it's reproducible) to
use as validation, since you need *some* data the model never trains on to
get an honest accuracy readout.

This writes `checkpoints/best.pth` (best validation PSNR so far) and
`checkpoints/last.pth` (most recent epoch, for resuming). Watch the
printed `val_PSNR` / `val_SSIM` each epoch — rising and plateauing is what
you want to see. Full detail on all flags is in `README.md`.

Training time depends entirely on your GPU and dataset size — with ~2900
training pairs (3200 minus the 10% val split) expect somewhere between a
couple hours and the better part of a day per full run on a single
consumer GPU.

## 3. How to execute and check the output is accurate

**(a) Dev/testing — accuracy during training:**
`train.py`'s validation loop reports PSNR/SSIM every epoch on the held-out
10% — that's your primary accuracy signal while developing. `inference.py`
is also available for spot-checking individual restored images and their
inference timing.

**(b) Exactly like KLA's benchmarking harness will run it — `.npy` in, `.npy` out:**

```bash
cd submission/team_name
cp ../../checkpoints/best.pth models/best.pth
python run.py <input_npy_dir> <output_npy_dir>
```

Then verify the outputs are both well-formed AND accurate:

```bash
python ../../verify_outputs.py \
    --input_dir <input_npy_dir> \
    --output_dir <output_npy_dir> \
    --gt_dir <ground_truth_npy_dir_if_you_have_one>
```

This checks:
- **Format correctness** — every input has a matching output, correct
  shape `(H,W)`/`(H,W,1)`, values in `[0,1]`, no NaN/Inf.
- **Accuracy** (only if `--gt_dir` given) — PSNR/SSIM per file plus the
  average, and flags the worst-scoring file so you know what to inspect.

Rule of thumb: **PSNR above ~30dB and SSIM above ~0.9** indicates strong
restoration quality; well below that means more training, more model
capacity (`--nb`), or adjusted loss weights (`losses.py`) are needed.

You won't have ground truth for KLA's real test set — the practical loop
is: use your own held-out validation split (already handled automatically
by `train.py`), confirm good PSNR/SSIM there, then run the exact
`run.py` → `verify_outputs.py` path on that same held-out set (saved as
.npy) as an end-to-end check that the packaged submission matches your dev
results, before packaging the real submission.

## 4. Final submission checklist

- [ ] Ran `inspect_data.py` and confirmed `dataset.py`'s normalization matches reality
- [ ] `submission/team_name/models/best.pth` is your actual best trained checkpoint
- [ ] `cd submission/team_name && python run.py <in> <out>` works from a clean shell with only `requirements.txt` installed
- [ ] `verify_outputs.py` reports 0 format problems on a batch of test inputs
- [ ] No internet calls anywhere in `run.py` (there aren't any in the version provided)
- [ ] `submission/team_name/` zipped up matches the exact structure KLA asked for
