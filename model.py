"""
model.py
========
The neural network architecture.

Design choices (why this architecture, in plain terms):

1. Single forward pass, no iterative sampling (unlike diffusion models).
   -> This is what makes inference fast (milliseconds, not minutes).

2. "Residual learning at the image level": instead of asking the network to
   invent the whole clean image from scratch, we give it a bicubic-upsampled
   version of the noisy input as a starting point, and the network only has
   to learn the *correction* (noise removal + missing detail). This is
   easier to learn, trains faster, and generalizes better to unseen data
   because the network isn't relying on memorized image content.

3. RRDB blocks (Residual-in-Residual Dense Blocks, from ESRGAN) as the
   workhorse. Each block densely connects its internal conv layers (like
   DenseNet) so gradients and fine detail flow easily, wrapped in two levels
   of residual (skip) connections so the network stays easy to train even
   when stacked deep. This combination is known to be good at exactly your
   two problems at once: denoising (dense connections reuse clean low-level
   features) and super-resolution (deep enough to hallucinate plausible
   high-frequency detail).

4. PixelShuffle for upsampling instead of transposed convolution or plain
   interpolation. Transposed convs cause checkerboard artifacts; PixelShuffle
   (sub-pixel convolution) rearranges channels into spatial resolution and is
   the standard, artifact-free way to upsample in SR networks.

5. No GAN loss / no adversarial training. GAN-based SR (e.g. Real-ESRGAN)
   produces very sharp results but *hallucinates* texture that isn't really
   there. For defect inspection that is dangerous: you could invent a defect
   that isn't real, or paper over one that is. We optimize for fidelity to
   ground truth instead of "looks nice."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseBlock(nn.Module):
    """
    One densely-connected block: 5 conv layers, each one sees the
    concatenation of the input plus every previous layer's output.
    This lets the network reuse low-level (noise-free, edge) features
    at every depth instead of re-deriving them, which helps a lot for
    denoising specifically.
    """
    def __init__(self, nf=64, gc=32):
        # nf = number of feature channels flowing through the network
        # gc = "growth channels", how many new channels each conv layer adds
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
        # Scale the block's contribution down (0.2) before adding it back
        # to the input. This "residual scaling" is a stability trick from
        # ESRGAN — without it, deep stacks of dense blocks are prone to
        # exploding activations early in training.
        return x + 0.2 * x5


class RRDB(nn.Module):
    """Residual in Residual Dense Block: three DenseBlocks + an outer skip."""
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
    """
    Full network.

    Input:  degraded grayscale image, shape (B, 1, H, W)
    Output: restored grayscale image, shape (B, 1, 2H, 2W)   [fixed 2x scale,
            matching your 128->256 and 256->512 cases]

    Pipeline:
      degraded image
        -> shallow feature extraction (1 conv)
        -> trunk of RRDB blocks (the "thinking" happens here, at low
           resolution, which is cheap)
        -> trunk conv + long skip connection (helps gradient flow)
        -> PixelShuffle upsampling x2 (this is where resolution is restored)
        -> a couple of HR conv layers to clean up the upsampled features
        -> add a bicubic-upsampled copy of the original input (residual
           learning — see module docstring)
    """
    def __init__(self, nf=64, nb=8, gc=32, scale=2):
        super().__init__()
        self.scale = scale

        # Shallow feature extraction: 1-channel image -> nf-channel features
        self.conv_first = nn.Conv2d(1, nf, 3, 1, 1)

        # Trunk: nb stacked RRDB blocks operating at INPUT resolution
        # (i.e. before upsampling) — this is what keeps inference fast,
        # since all the heavy computation happens on the smaller image.
        self.trunk = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.trunk_conv = nn.Conv2d(nf, nf, 3, 1, 1)

        # Upsampling head: conv to expand channels by scale^2, then
        # PixelShuffle rearranges those channels into spatial resolution.
        self.upconv = nn.Conv2d(nf, nf * (scale ** 2), 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(scale)
        self.hr_conv1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.hr_conv2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 1, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        # x is expected to already be normalized (see dataset.py), and may
        # exceed [0, 1] slightly because of speckle noise pushing values
        # out of range — the network is trained to handle that, so we do
        # NOT clamp the input here.

        feat = self.conv_first(x)
        trunk_out = self.trunk_conv(self.trunk(feat))
        feat = feat + trunk_out  # long skip connection around the whole trunk

        up = self.lrelu(self.pixel_shuffle(self.upconv(feat)))
        up = self.lrelu(self.hr_conv1(up))
        up = self.lrelu(self.hr_conv2(up))
        residual = self.conv_last(up)

        # Base: a simple bicubic upsample of the raw input. The network's
        # job is only to predict the *correction* on top of this baseline.
        base = F.interpolate(x, scale_factor=self.scale, mode='bicubic',
                              align_corners=False)

        out = base + residual
        return out


def build_model(nf=64, nb=8, gc=32, scale=2):
    """Factory function so train.py / inference.py don't need to know
    the class name or default hyperparameters."""
    return RestorationNet(nf=nf, nb=nb, gc=gc, scale=scale)


if __name__ == "__main__":
    # Quick sanity check: run a dummy tensor through the model and print
    # shapes + parameter count. Run `python model.py` to verify the
    # architecture is wired correctly before you start training.
    model = build_model()
    x = torch.randn(2, 1, 128, 128)
    y = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Input:  {tuple(x.shape)}")
    print(f"Output: {tuple(y.shape)}")
    print(f"Parameters: {n_params/1e6:.2f}M")
