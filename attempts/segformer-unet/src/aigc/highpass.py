"""High-pass residual stem (E013), after Group 31's +0.042 on SegFormer.

30 fixed SRM high-pass filters (Fridrich & Kodovsky 2012, "Rich Models for Steganalysis") are applied
to each of R, G, B -> 90 residual maps that keep the noise and drop the image content. They feed the
encoder's first convolution through an extra, zero-initialised weight, so at step 0 the network
computes exactly what the pretrained one did and learns how much of the residuals to use.

Filter families (count, normalising step q): 1st order (8, q=1), 2nd order (4, q=2), 3rd order (8, q=3),
3x3 square (1, q=4), 3x3 edge (4, q=4), 5x5 square (1, q=12), 5x5 edge (4, q=12).
Residuals are computed on 0-255 pixel values, divided by q and clipped to [-3, 3] (SRM truncation),
then scaled to [-1, 1].
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import STD

T = 3.0  # SRM truncation threshold


def _line(coeffs, direction, offset):
    """5x5 kernel with coeffs placed along `direction`, starting `offset` steps before the centre."""
    k = np.zeros((5, 5), np.float32)
    dy, dx = direction
    for i, c in enumerate(coeffs):
        s = i - offset
        k[2 + s * dy, 2 + s * dx] += c
    return k


def srm_kernels():
    """30 high-pass kernels as a (30, 5, 5) array, each divided by its q. All sum to zero."""
    dirs8 = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    dirs4 = [(0, 1), (1, 1), (1, 0), (1, -1)]
    ks = []
    ks += [_line([-1, 1], d, 0) / 1 for d in dirs8]                 # 1st order: x[i+1] - x[i]
    ks += [_line([1, -2, 1], d, 1) / 2 for d in dirs4]              # 2nd order
    ks += [_line([-1, 3, -3, 1], d, 1) / 3 for d in dirs8]          # 3rd order
    sq3 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32)
    sq5 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                    [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32)
    pad3 = lambda a: np.pad(a, 1)  # noqa: E731
    ks.append(pad3(sq3) / 4)
    e3 = sq3.copy(); e3[2] = 0                                       # top two rows of square 3x3
    ks += [pad3(np.rot90(e3, r)) / 4 for r in range(4)]
    ks.append(sq5 / 12)
    e5 = sq5.copy(); e5[3:] = 0                                      # top three rows of square 5x5
    ks += [np.rot90(e5, r) / 12 for r in range(4)]
    k = np.stack([np.ascontiguousarray(x) for x in ks]).astype(np.float32)
    assert k.shape == (30, 5, 5)
    return k


class HighPassStem(nn.Module):
    """Wraps the encoder's first convolution: conv(x) + conv_hp(residuals(x)), conv_hp zero-initialised."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        assert conv.in_channels == 3 and conv.groups == 1
        self.conv = conv
        k = torch.from_numpy(srm_kernels())                          # (30, 5, 5)
        self.register_buffer("filters", k.repeat(3, 1, 1).unsqueeze(1), persistent=False)  # (90, 1, 5, 5)
        self.register_buffer("std255", torch.tensor(STD).view(1, 3, 1, 1) * 255.0, persistent=False)
        self.highpass_weight = nn.Parameter(torch.zeros(conv.out_channels, 90, *conv.kernel_size))

    def residuals(self, x):
        """x: ImageNet-normalised (B, 3, H, W). Filters sum to zero, so the mean drops out."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            raw = x.float() * self.std255
            r = F.conv2d(F.pad(raw, (2, 2, 2, 2), mode="reflect"), self.filters, groups=3)
            return r.clamp(-T, T) / T

    def forward(self, x):
        y = self.conv(x)
        r = self.residuals(x)  # fp32; under autocast the conv below casts it like any other input
        return y + F.conv2d(r, self.highpass_weight, stride=self.conv.stride, padding=self.conv.padding,
                            dilation=self.conv.dilation)


class ExtraInputStem(nn.Module):
    """Wraps the encoder's first convolution for an input of 3 + n_extra channels (E015: JPEG-trace maps):
    conv(rgb) + conv_extra(extra), conv_extra zero-initialised, so at step 0 the model is the RGB one."""

    def __init__(self, conv: nn.Conv2d, n_extra: int):
        super().__init__()
        assert conv.in_channels == 3 and conv.groups == 1
        self.conv = conv
        self.extra_weight = nn.Parameter(torch.zeros(conv.out_channels, n_extra, *conv.kernel_size))

    def forward(self, x):
        y = self.conv(x[:, :3])
        return y + F.conv2d(x[:, 3:], self.extra_weight, stride=self.conv.stride,
                            padding=self.conv.padding, dilation=self.conv.dilation)


def _replace_first_conv(model, make):
    for name, mod in model.encoder.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            parent = model.encoder
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], make(mod))
            return model
    raise ValueError("no 3-channel Conv2d found in the encoder")


def add_highpass(model: nn.Module) -> nn.Module:
    """Replace the first 3-channel Conv2d inside model.encoder with a HighPassStem (in place)."""
    return _replace_first_conv(model, HighPassStem)


def add_extra_inputs(model: nn.Module, n_extra: int) -> nn.Module:
    """Let the model take 3 + n_extra input channels through a zero-initialised extra stem weight."""
    return _replace_first_conv(model, lambda conv: ExtraInputStem(conv, n_extra))
