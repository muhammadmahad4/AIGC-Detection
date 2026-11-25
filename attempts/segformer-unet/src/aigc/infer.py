"""Full-resolution inference: sliding window with Gaussian blending.

TTA: horizontal flip (hflip_tta) or all 8 flips/rotations (tta8). Tiles are square, so rotations
keep their shape.
"""

import torch
import torch.nn.functional as F


def _starts(length, tile, stride):
    if length <= tile:
        return [0]
    s = list(range(0, length - tile, stride))
    s.append(length - tile)
    return s


def _gaussian_window(tile, device, sigma_frac=0.25):
    ax = torch.arange(tile, device=device, dtype=torch.float32) - (tile - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * (sigma_frac * tile) ** 2))
    w = g[:, None] * g[None, :]
    return (w / w.max()).clamp_min(1e-3)


def _d4(t, k, flip):
    """One of the 8 flip/rotation views of a batch of square tiles."""
    return torch.rot90(t.flip(-1) if flip else t, k, dims=(-2, -1))


def _d4_inv(t, k, flip):
    t = torch.rot90(t, -k, dims=(-2, -1))
    return t.flip(-1) if flip else t


@torch.no_grad()
def predict_prob(model, x, tile=768, overlap=0.25, batch_size=8, hflip_tta=False, amp_dtype=None,
                 tta8=False):
    """x: (1, 3, H, W) normalized tensor on the model's device. Returns (H, W) float32 probabilities.
    hflip_tta: average logits with a mirrored copy (2 passes). tta8: average over all 8 flip/rotation
    views of each tile (8 passes, ~4x slower than hflip; E009). tta8 overrides hflip_tta."""
    _, _, h, w = x.shape
    ph, pw = max(0, tile - h), max(0, tile - w)
    if ph or pw:
        mode = "reflect" if ph < h and pw < w else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    H, W = x.shape[-2:]
    stride = max(1, int(tile * (1 - overlap)))
    coords = [(y, xx) for y in _starts(H, tile, stride) for xx in _starts(W, tile, stride)]

    weight = _gaussian_window(tile, x.device)
    acc = torch.zeros((H, W), device=x.device)
    norm = torch.zeros((H, W), device=x.device)

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        tiles = torch.cat([x[:, :, y:y + tile, xx:xx + tile] for y, xx in chunk])
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            if tta8:
                logits = sum(_d4_inv(model(_d4(tiles, k, f)).float(), k, f)
                             for k in range(4) for f in (False, True)) / 8
            else:
                logits = model(tiles).float()
            if hflip_tta and not tta8:
                logits = (logits + model(tiles.flip(-1)).float().flip(-1)) / 2
        probs = torch.sigmoid(logits[:, 0])
        for p, (y, xx) in zip(probs, chunk):
            acc[y:y + tile, xx:xx + tile] += p * weight
            norm[y:y + tile, xx:xx + tile] += weight

    return (acc / norm)[:h, :w]
