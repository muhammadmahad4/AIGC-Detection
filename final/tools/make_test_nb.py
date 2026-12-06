"""Build final/test.ipynb from the TA template: template cells kept verbatim, header filled in,
our implementation in place of the TODO cell. Run from the repo root."""
import copy
import json
from pathlib import Path

TPL = Path("final/TestTemplate_2026_Inference_Verification_ColumnMajor.ipynb")
OUT = Path("final/test.ipynb")
nb = json.loads(TPL.read_text(encoding="utf-8"))
cells = nb["cells"]
assert "STUDENT TODO" in "".join(cells[3]["source"]) and "mask_to_rle" in "".join(cells[5]["source"])


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


HEADER = r"""
**Group Name:** Course Project Group 26
**Members:** Mohammad Omer Bin ABDULLAH, Muhammad MAHAD, Ashar Ahmed SIDDIQUI, Mahin KHATTAK

# CS4487 — Test Code (2026): AI-edited region localisation

**For TAs:** change `test_dir` and `model_path` in the next cell, then *Run All*. Nothing else needs editing.

## What this notebook runs

An **ensemble of two segmentation networks** (`model.pth` holds both, as a plain dictionary of tensors):

| Member | Network | Trained on | Public Kaggle (alone) |
|---|---|---|---|
| `e015` | U-Net + ConvNeXt-Large encoder (ImageNet-22k), 5 input channels | 4,000 labelled photos + 400 pseudo-labelled public-test photos (teacher: an RGB-only ConvNeXt-L) | 0.98981 |
| `e020` | same architecture | all 5,000 labelled photos + 400 pseudo-labelled public-test photos (teacher: a JPEG-trace model) | 0.98637 |
| **ensemble** | mean of the two probability maps, threshold 0.4 | | **0.99338** |

**Inputs.** RGB plus two **JPEG-trace maps** computed from the image itself (cell *JPEG-trace input
channels* below). The source photos were JPEGs once, so untouched pixels still carry JPEG traces
(8×8 DCT-lattice consistency and colours reachable by a JPEG decoder) while AI-regenerated pixels do not.

**Inference.** Full resolution (no resizing): 1024×1024 tiles with 25% overlap and Gaussian blending,
averaged over the 8 flips/rotations of each tile (8-way TTA), for each member; then the two probability
maps are averaged and thresholded at 0.4. A mask is never empty: if nothing passes the threshold, the
pixels above half the image's maximum probability are kept.

**Runtime and hardware.** ~1 hour for 500 images on one NVIDIA A40 (bf16). Works on any CUDA GPU
(fp32 when bf16 is not supported, ~8 GB memory) and on CPU (very slow). To trade a little accuracy for
speed, set `TTA = 2` or `TTA = 1` in the *Inference* cell (about 4× / 8× faster).

**Environment.** `environment.txt` (Python 3.10, torch 2.9, segmentation-models-pytorch 0.6, timm 1.0, scipy).
No internet is needed: the networks are built with `encoder_weights=None` and all weights come from `model.pth`.

**More.** How the two members were trained (pseudo-labelling chain, ablations, failure analysis) is in our
report notebook `report.ipynb`. Code: https://github.com/muhammadmahad4/AIGC-Detection
"""

JPEG = r'''
# ============================================================ JPEG-trace input channels
# The same function computed the training inputs, so training and test inputs are identical.
# 1. lattice map: find the 8x8 JPEG block grid, estimate the quantisation step q of each DCT frequency
#    from the image itself, and score each block by mean cos(2*pi*c/q) over its coefficients:
#    1 = coefficients sit on the JPEG lattice (untouched), 0 = regenerated, 0.5 = no evidence.
# 2. colour-table map: 1 where the pixel's exact RGB value can come out of a JPEG decoder
#    (libjpeg-turbo integer YCbCr->RGB), 0 where it cannot.
from scipy.fft import dctn

_YCBCR_TABLE = None


def build_ycbcr_table():
    """Boolean array of 2**24: True where RGB = (r<<16)|(g<<8)|b is producible by libjpeg-turbo's
    integer YCbCr->RGB conversion (jdcolor.c, SCALEBITS=16) from some integer Y, Cb, Cr in 0..255."""
    fix = lambda v: int(v * 65536 + 0.5)  # noqa: E731
    half = 1 << 15
    x = np.arange(256, dtype=np.int64) - 128
    cr_r = (fix(1.40200) * x + half) >> 16
    cb_b = (fix(1.77200) * x + half) >> 16
    cr_g = -fix(0.71414) * x
    cb_g = -fix(0.34414) * x + half
    table = np.zeros(1 << 24, dtype=bool)
    cb, cr = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    cb, cr = cb.ravel(), cr.ravel()
    g_off = (cb_g[cb] + cr_g[cr]) >> 16
    for y in range(256):
        r = np.clip(y + cr_r[cr], 0, 255)
        g = np.clip(y + g_off, 0, 255)
        b = np.clip(y + cb_b[cb], 0, 255)
        table[(r << 16) | (g << 8) | b] = True
    return table


def colour_table_map(img):
    """(H, W, 3) uint8 -> (H, W) float32 in {0, 1}."""
    global _YCBCR_TABLE
    if _YCBCR_TABLE is None:
        _YCBCR_TABLE = build_ycbcr_table()
    i = img.astype(np.int32)
    return _YCBCR_TABLE[(i[..., 0] << 16) | (i[..., 1] << 8) | i[..., 2]].astype(np.float32)


_LOW_AC = [1, 8, 16, 9, 2, 3, 10, 17, 24, 32]   # zig-zag positions of the 10 lowest AC frequencies


def _blocks_dct(y, oy, ox, max_blocks=None):
    nby, nbx = (y.shape[0] - oy) // 8, (y.shape[1] - ox) // 8
    if max_blocks:  # central window of at most max_blocks x max_blocks blocks
        by0, bx0 = max(0, (nby - max_blocks) // 2), max(0, (nbx - max_blocks) // 2)
        nby, nbx = min(nby, max_blocks), min(nbx, max_blocks)
        oy, ox = oy + 8 * by0, ox + 8 * bx0
    blocks = y[oy:oy + nby * 8, ox:ox + nbx * 8].reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3) - 128.0
    return dctn(blocks, axes=(2, 3), norm="ortho").reshape(nby * nbx, 64), nby, nbx


def _fit(c, q):
    """Lattice fit of coefficients c to step q: mean cos(2*pi*c/q) over |c| > q/2, and the sample count."""
    sel = c[np.abs(c) > q / 2]
    return (float(np.cos(2 * np.pi * sel / q).mean()) if sel.size else 0.0), sel.size


def _grid_offset(y, max_blocks=64, min_samples=30):
    """Offset (oy, ox) of the 8x8 grid whose low frequencies fit a lattice best; None if no JPEG trace."""
    best, best_score = None, 0.0
    for oy in range(8):
        for ox in range(8):
            coef, _, _ = _blocks_dct(y, oy, ox, max_blocks)
            score = 0.0
            for f in _LOW_AC:
                c = coef[:, f]
                fits = [f_ for f_, n in (_fit(c, q) for q in range(3, 17)) if n >= min_samples]
                score += max(fits, default=0.0)
            if score > best_score:
                best, best_score = (oy, ox), score
    return best if best_score / len(_LOW_AC) > 0.4 else None


def _estimate_q(c, min_samples=50, strength=0.6, qmax=64):
    """Largest step q (3..qmax) whose lattice explains the coefficients c, or 0 if none does."""
    c = c[np.abs(c) > 1.0]
    if c.size > 20000:
        c = c[np.random.default_rng(0).choice(c.size, 20000, replace=False)]
    for q in range(qmax, 2, -1):
        fit, n = _fit(c, q)
        if n >= min_samples and fit > strength:
            return q
    return 0


def lattice_map(img, min_freqs=3, min_coeffs=3):
    """(H, W, 3) uint8 -> (H, W) float32 in [0, 1]: per-8x8-block JPEG-lattice consistency, 0.5 = no evidence."""
    h, w = img.shape[:2]
    out = np.full((h, w), 0.5, np.float32)
    rgb = img.astype(np.float32)
    y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if h < 64 or w < 64:
        return out
    grid = _grid_offset(y)
    if grid is None:
        return out
    oy, ox = grid
    coef, nby, nbx = _blocks_dct(y, oy, ox)
    q = np.array([0] + [_estimate_q(coef[:, f]) for f in range(1, 64)])
    freqs = np.nonzero(q >= 3)[0]
    if freqs.size < min_freqs:
        return out
    c, qf = coef[:, freqs], q[freqs].astype(np.float32)
    informative = np.abs(c) > qf / 2
    n = informative.sum(1)
    s = (np.cos(2 * np.pi * c / qf) * informative).sum(1) / np.maximum(n, 1)
    score = np.where(n >= min_coeffs, (s + 1) / 2, 0.5).astype(np.float32).reshape(nby, nbx)
    out[oy:oy + nby * 8, ox:ox + nbx * 8] = np.repeat(np.repeat(score, 8, 0), 8, 1)
    return out


def aux_maps(img):
    """(H, W, 3) uint8 -> (H, W, 2) uint8: [lattice, colour table], each scaled to 0..255."""
    lat = lattice_map(img)
    tab = colour_table_map(img)
    return np.stack([np.round(lat * 255), tab * 255], axis=-1).astype(np.uint8)
'''

MODEL = r'''
# ============================================================ Model: U-Net + ConvNeXt-L, 5 input channels
import segmentation_models_pytorch as smp
import torch.nn as nn

MEMBERS = ("e015", "e020")                     # keys in model.pth
ENCODER = "tu-convnext_large.fb_in22k_ft_in1k"  # timm ConvNeXt-Large; weights come from model.pth


class ExtraInputStem(nn.Module):
    """The encoder's first convolution for 3 + n_extra input channels: conv(rgb) + conv_extra(jpeg maps).
    In training conv_extra started at zero, so the network began as the pretrained RGB one."""

    def __init__(self, conv, n_extra):
        super().__init__()
        self.conv = conv
        self.extra_weight = nn.Parameter(torch.zeros(conv.out_channels, n_extra, *conv.kernel_size))

    def forward(self, x):
        y = self.conv(x[:, :3])
        return y + F.conv2d(x[:, 3:], self.extra_weight, stride=self.conv.stride,
                            padding=self.conv.padding, dilation=self.conv.dilation)


def build_member():
    net = smp.Unet(encoder_name=ENCODER, encoder_weights=None, classes=1)   # no download
    for name, mod in net.encoder.named_modules():                           # first 3-channel conv
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            parent = net.encoder
            *path, last = name.split(".")
            for p in path:
                parent = getattr(parent, p)
            setattr(parent, last, ExtraInputStem(mod, 2))
            return net
    raise RuntimeError("no 3-channel convolution found in the encoder")


class Ensemble(nn.Module):
    def __init__(self):
        super().__init__()
        self.members = nn.ModuleDict({k: build_member() for k in MEMBERS})


def build_model():
    return Ensemble()


def load_model(model_path, device):
    """model.pth = {"e015": state_dict, "e020": state_dict}: plain tensors, loads with weights_only=True.
    Weights are stored in fp16 (fp32 where a value exceeds the fp16 range) and loaded into fp32."""
    model = build_model()
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    for k in MEMBERS:
        model.members[k].load_state_dict(checkpoint[k])
    model.to(device).eval()
    print(f"Loaded {len(MEMBERS)} members: {', '.join(MEMBERS)}")
    return model
'''

INFER = r'''
# ============================================================ Inference
THRESHOLD = 0.4    # chosen on validation (fold 0) for both members
TILE, OVERLAP = 1024, 0.25
TTA = 8            # 8 = all flips/rotations (our submissions); 2 = horizontal flip; 1 = none
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize(img5):
    """(H, W, 5) uint8 = RGB + 2 JPEG maps -> (5, H, W) float32: RGB ImageNet-normalised, maps in [-1, 1]."""
    x = img5.astype(np.float32) / 255.0
    x[..., :3] = (x[..., :3] - MEAN) / STD
    x[..., 3:] = x[..., 3:] * 2 - 1
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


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


def _views(tta):
    """(rotation k, horizontal flip) pairs: the dihedral views averaged at test time."""
    if tta == 8:
        return [(k, f) for k in range(4) for f in (False, True)]
    return [(0, False), (0, True)] if tta == 2 else [(0, False)]


@torch.no_grad()
def predict_prob(net, x, amp_dtype, batch_size):
    """x: (1, 5, H, W) on the device. Sliding 1024 tiles, Gaussian blending -> (H, W) probabilities."""
    _, _, h, w = x.shape
    ph, pw = max(0, TILE - h), max(0, TILE - w)
    if ph or pw:   # small image: pad up to one tile
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if ph < h and pw < w else "replicate")
    H, W = x.shape[-2:]
    stride = max(1, int(TILE * (1 - OVERLAP)))
    coords = [(y, xx) for y in _starts(H, TILE, stride) for xx in _starts(W, TILE, stride)]
    weight = _gaussian_window(TILE, x.device)
    acc = torch.zeros((H, W), device=x.device)
    norm = torch.zeros((H, W), device=x.device)
    views = _views(TTA)
    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        tiles = torch.cat([x[:, :, y:y + TILE, xx:xx + TILE] for y, xx in chunk])
        with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = 0
            for k, f in views:
                v = torch.rot90(tiles.flip(-1) if f else tiles, k, dims=(-2, -1))
                out = torch.rot90(net(v).float(), -k, dims=(-2, -1))
                logits = logits + (out.flip(-1) if f else out)
            logits = logits / len(views)
        for p, (y, xx) in zip(torch.sigmoid(logits[:, 0]), chunk):
            acc[y:y + TILE, xx:xx + TILE] += p * weight
            norm[y:y + TILE, xx:xx + TILE] += weight
    return (acc / norm)[:h, :w]


def predict_binary_mask(model, image, device):
    """PIL RGB image -> (height, width) uint8 mask of 0/1, never empty."""
    rgb = np.asarray(image.convert("RGB"))
    x = normalize(np.concatenate([rgb, aux_maps(rgb)], axis=-1))[None].to(device)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16 else None        # trained in bf16; fp32 elsewhere (no fp16 overflow)
    batch_size = 4 if bf16 else 1
    prob = sum(predict_prob(net, x, amp_dtype, batch_size) for net in model.members.values()) / len(model.members)
    mask = prob >= THRESHOLD
    if not mask.any():
        mask = prob >= prob.max() * 0.5
    return mask.cpu().numpy().astype(np.uint8)
'''

new = [md(HEADER), cells[1], cells[2],
       md("### JPEG-trace input channels"), code(JPEG),
       md("### Model and checkpoint loading"), code(MODEL),
       md("### Inference: tiled, 8-way TTA, two-model ensemble"), code(INFER)] + cells[4:]
out = copy.deepcopy(nb)
out["cells"] = new
out["metadata"]["language_info"] = {"name": "python", "version": "3.10"}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {OUT}: {len(new)} cells")
