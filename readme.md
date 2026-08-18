# Chip Inspection Image Restoration

Joint denoising + super-resolution model for semiconductor inspection images.
Single forward-pass CNN (no diffusion, no GAN) — optimized for fast
inference while removing speckle/Gaussian noise and upscaling 2x
(128→256 or 256→512).

## 1. Set up your environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

If you have an NVIDIA GPU, install the CUDA build of torch instead (check
https://pytorch.org/get-started/locally/ for the right command for your
CUDA version) — training on CPU will work but will be much slower.

## 2. Arrange your dataset

Unzip KLA's dataset and arrange it into this structure (rename/move files
as needed — a short script to do this automatically is below if your zip
has a different layout):

```
dataset_root/
    train/
        degraded/
            0001.png
            0002.png
            ...
        ground_truth/
            0001.png
            0002.png
            ...
    val/
        degraded/
            ...
        ground_truth/
            ...
```

**Filenames must match 1:1 between `degraded/` and `ground_truth/`** —
`degraded/0001.png` is assumed to be the noisy/downsampled version of
`ground_truth/0001.png`. Held out ~10-15% of your data for `val/` — ideally
split so some *data origin types* are more represented in val than train,
so validation numbers actually predict how you'll do on the OOD test set
KLA releases later, not just on more-of-the-same data.

If your zip's structure doesn't match this (e.g. one folder per sample with
both images inside, or a CSV manifest), paste me the `unzip -l` / folder
tree output and I'll adjust `dataset.py`'s file-listing logic — nothing
else needs to change.

**Important — check your bit depth.** `dataset.py` assumes 8-bit images
(pixel values 0-255). If `python -c "from PIL import Image; import numpy as np; print(np.array(Image.open('path/to/one.png')).dtype, np.array(Image.open('path/to/one.png')).max())"`
prints something like `uint16` and a max over 255, tell me — you'll need to
change `MAX_VAL` in `dataset.py`.

## 3. Sanity-check the pieces before training

```bash
python model.py                          # prints model shapes + param count
python dataset.py dataset_root/train      # prints one sample's shape/range
```

Both should run without errors. If `dataset.py` throws a resolution
mismatch assertion, your `--scale` doesn't match your actual downsampling
factor for that pair, or the degraded/ground_truth folders are out of sync.

## 4. Train

```bash
python train.py \
    --data_root dataset_root \
    --epochs 100 \
    --batch_size 16 \
    --scale 2 \
    --crop_size 128 \
    --ckpt_dir checkpoints
```

Notes:
- `--batch_size 16` assumes a mid-range GPU (e.g. 8GB VRAM). Drop to 4-8 if
  you get an out-of-memory error, or drop `--crop_size` to 96.
- `--crop_size` is in ground-truth pixels. 128 means training on 128x128
  GT crops paired with 64x64 degraded crops (at scale=2).
- Expect **hours, not minutes**, for a real run — RRDB nets aren't huge but
  training to convergence on a full dataset typically takes 50-150 epochs.
  Watch `val_PSNR` in the printed log; it should rise and plateau.
- Checkpoints saved to `checkpoints/`: `last.pth` (every epoch),
  `best.pth` (best validation PSNR so far), `epoch_N.pth` (periodic).
- To resume an interrupted run: add `--resume checkpoints/last.pth`.

## 5. Run inference / benchmark speed

```bash
# one image
python inference.py --ckpt checkpoints/best.pth \
    --input some_degraded_image.png --output restored.png

# a whole folder, with per-image timing printed
python inference.py --ckpt checkpoints/best.pth \
    --input degraded_folder/ --output_dir restored_folder/

# also export a TorchScript file for deployment
python inference.py --ckpt checkpoints/best.pth \
    --export_torchscript model.pt
```

The batch mode prints per-image and average inference time in milliseconds
— this is the number you'd quote for the "speed matters" requirement.

## 6. What each file does

| File | Role |
|---|---|
| `model.py` | The network architecture (RRDB trunk + PixelShuffle upsampling + residual/bicubic skip). This is what defines *how* restoration happens. |
| `dataset.py` | Loads paired degraded/ground-truth images, crops, augments, normalizes. |
| `losses.py` | Training objective: L1 (fidelity) + gradient loss (sharp edges, no ringing) + SSIM (structural fidelity). No GAN/adversarial loss on purpose — see the docstring in `model.py` for why. |
| `metrics.py` | PSNR / SSIM computed at validation time — the numbers you report, not used for backprop. |
| `train.py` | The training loop: batches through data, computes loss, updates weights, validates each epoch, checkpoints. |
| `inference.py` | Loads a trained checkpoint and runs it on new images; measures speed; can export TorchScript. |

## 7. Why this architecture (short version)

- **One forward pass, no iterative denoising steps** → fast inference,
  directly addressing the "speed matters" requirement. A diffusion-based
  restorer would likely score higher on pure image quality but is
  disqualified by your own stated speed constraint.
- **Residual learning on top of a bicubic upsample** → the network only
  has to learn the *correction* (remove grain, sharpen edges, add missing
  detail), not reconstruct images from nothing. This trains faster and
  generalizes better to image types it hasn't seen — directly relevant to
  your OOD test requirement.
- **Dense connections inside each RRDB block** → the network can pass
  clean, low-level detail forward at every depth instead of re-deriving it,
  which is specifically good for denoising (keeps real detail, removes
  grain) as opposed to a plain deep CNN, which tends to blur.
- **No GAN, no heavy perceptual loss** → avoids hallucinating texture/detail
  that isn't actually present in the ground truth, which is a real risk in
  a defect-inspection setting where a hallucinated feature could be
  mistaken for (or hide) an actual defect.

## 8. Reasonable next steps once you have real numbers

- If val_PSNR plateaus too low: increase `--nb` (more RRDB blocks, more
  capacity) or train longer; check that the resolution/scale assertions in
  `dataset.py` aren't silently misfiring on part of your data.
- If it does great in-distribution but poorly on OOD test data: that's a
  generalization gap — try heavier augmentation, or hold out an entire
  data-origin type from training as a proxy OOD validation set during
  development so you can iterate against it before the real test set drops.
- If inference is too slow for the benchmark: reduce `--nf`/`--nb`, or use
  the TorchScript export, or explore fp16 inference (`model.half()`) on GPU.
