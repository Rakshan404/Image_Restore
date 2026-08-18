# KLA Chip Inspection Image Restoration — Submission

## Setup
```
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
No internet access, API keys, or additional downloads are required at
inference time — model weights are bundled locally in `models/best.pth`.

## Run
```
python run.py <input-dir> <output-dir>
```
- Reads every `.npy` file in `<input-dir>`.
- Writes one restored `.npy` file per input to `<output-dir>` (created
  automatically if missing), using the same filename as the input.
- Output arrays are grayscale, shape `(H, W)` or `(H, W, 1)` (matching the
  input's shape convention), float32, values clipped to `[0, 1]`, with any
  NaN/Inf sanitized to valid values.
- Runs on GPU automatically if available (falls back to CPU otherwise).

## Folder contents
- `run.py` — standalone evaluation script (self-contained).
- `models/best.pth` — trained model weights.
- `requirements.txt` — pinned dependencies.

## Architecture (brief)
Single-pass RRDB CNN with PixelShuffle 2x upsampling and a bicubic-upsample
residual skip. Trained with L1 + gradient (edge) + SSIM loss, no
adversarial/perceptual loss.
