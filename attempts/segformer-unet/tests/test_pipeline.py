"""Shape and wiring checks that run on CPU in seconds (no pretrained weights, no real data)."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from aigc.data import FullImages, TrainCrops
from aigc.infer import predict_prob
from aigc.losses import BCEDice
from aigc.models import build_model
from aigc.rle import mask_to_rle


def _fake_dataset(tmp_path, sizes=((300, 410), (90, 120))):
    rows = []
    for i, (h, w) in enumerate(sizes):
        img = (np.random.default_rng(i).random((h, w, 3)) * 255).astype(np.uint8)
        Image.fromarray(img).save(tmp_path / f"{i:06d}.webp", lossless=True)
        m = np.zeros((h, w), np.uint8); m[h // 4: h // 2, w // 3: w // 2] = 1
        rows.append({"ID": f"{i:06d}", "annotation": mask_to_rle(m), "height": h, "width": w})
    return pd.DataFrame(rows)


def test_train_crops_shapes(tmp_path):
    df = _fake_dataset(tmp_path)
    ds = TrainCrops(df, tmp_path, crop_size=128)
    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == (3, 128, 128) and y.shape == (1, 128, 128)
        assert set(y.unique().tolist()) <= {0.0, 1.0}


def test_robust_augmentation_shapes(tmp_path):
    df = _fake_dataset(tmp_path)
    ds = TrainCrops(df, tmp_path, crop_size=128, scale_range=(0.75, 1.25), color_jitter=0.1)
    for _ in range(10):
        for i in range(len(ds)):
            x, y = ds[i]
            assert x.shape == (3, 128, 128) and y.shape == (1, 128, 128)
            assert set(y.unique().tolist()) <= {0.0, 1.0}
            assert torch.isfinite(x).all()


def test_full_images_and_sliding_window(tmp_path):
    df = _fake_dataset(tmp_path)
    model = build_model({"arch": "segformer", "encoder": "mit_b0"}, pretrained=False).eval()
    for x, m, _ in FullImages(df, tmp_path):
        prob = predict_prob(model, x[None], tile=128, overlap=0.25, batch_size=4, hflip_tta=True)
        assert prob.shape == m.shape
        assert torch.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1


def test_lovasz_loss():
    from aigc.losses import lovasz_hinge
    t = torch.zeros(2, 1, 16, 16); t[0, :, 4:8, 4:8] = 1           # second image has no edit
    perfect = (t * 2 - 1) * 10                                     # confident and correct
    wrong = -perfect
    assert lovasz_hinge(perfect, t) < 1e-6
    assert lovasz_hinge(wrong, t) > 1.0
    lg = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss = BCEDice(lovasz_weight=1.0)(lg, t)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(lg.grad).all()


def test_model_output_and_loss():
    model = build_model({"arch": "segformer", "encoder": "mit_b0"}, pretrained=False)
    x = torch.randn(2, 3, 128, 128)
    out = model(x)
    assert out.shape == (2, 1, 128, 128)
    loss = BCEDice()(out, torch.zeros_like(out))
    loss.backward()
    assert torch.isfinite(loss)


def test_pseudo_labels_and_mixed_image_dirs(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from make_pseudo import pseudo_label
    from aigc.rle import rle_to_mask

    # pseudo_label: threshold rule, never-empty fallback, confidence
    p = np.zeros((40, 50), np.uint8); p[10:20, 10:20] = 250; p[20:22, 10:20] = 128
    mask, conf = pseudo_label(p, 0.4)
    assert mask.sum() == 120 and 0 < conf < 1
    weak = np.full((8, 8), 20, np.uint8); weak[2, 2] = 60
    mask, _ = pseudo_label(weak, 0.4)
    assert mask.sum() >= 1                                  # never empty

    # TrainCrops reads each row from its own image_dir (train and test folders mixed)
    tr, te = tmp_path / "train", tmp_path / "test"
    tr.mkdir(); te.mkdir()
    df_tr, df_te = _fake_dataset(tr), _fake_dataset(te, sizes=((200, 260),))
    df_te["ID"] = "009999"
    (te / "000000.webp").rename(te / "009999.webp")
    df = pd.concat([df_tr.assign(image_dir=str(tr)), df_te.assign(image_dir=str(te))], ignore_index=True)
    ds = TrainCrops(df, tmp_path / "missing", crop_size=128)
    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == (3, 128, 128) and y.shape == (1, 128, 128)
    assert rle_to_mask(df.annotation[2], 200, 260).sum() > 0


def test_tta8_undoes_each_view():
    from aigc.infer import _d4, _d4_inv
    t = torch.arange(2 * 1 * 5 * 5, dtype=torch.float32).reshape(2, 1, 5, 5)
    views = {(k, f) for k in range(4) for f in (False, True)}
    outs = [_d4(t, k, f) for k, f in views]
    assert len({tuple(o.flatten().tolist()) for o in outs}) == 8          # 8 distinct views
    for k, f in views:
        assert torch.equal(_d4_inv(_d4(t, k, f), k, f), t)               # each one undone exactly

    # A per-pixel model is unaffected by flips/rotations, so tta8 must give the same map as no TTA,
    # including on a non-square image with several overlapping tiles.
    model = torch.nn.Conv2d(3, 1, 1).eval()
    x = torch.randn(1, 3, 150, 230)
    p0 = predict_prob(model, x, tile=96, overlap=0.25, batch_size=4)
    p8 = predict_prob(model, x, tile=96, overlap=0.25, batch_size=4, tta8=True)
    assert p8.shape == (150, 230) and torch.allclose(p0, p8, atol=1e-5)


def test_compact_state_keeps_large_values_in_fp32():
    from aigc.train import compact_state
    state = {"w": torch.randn(4, 4), "running_var": torch.tensor([1.0, 7e4, 2.0]), "n": torch.tensor(5)}
    out = compact_state(state)
    assert out["w"].dtype == torch.float16                     # ordinary weights shrink
    assert out["running_var"].dtype == torch.float32           # 7e4 would be inf in fp16
    assert torch.isfinite(out["running_var"]).all() and out["running_var"][1] == 7e4
    assert out["n"].dtype == torch.int64


def test_highpass_stem():
    import copy
    from aigc.highpass import srm_kernels, HighPassStem, add_highpass
    k = srm_kernels()
    assert k.shape == (30, 5, 5) and np.allclose(k.reshape(30, -1).sum(1), 0, atol=1e-6)        # all high-pass
    assert len({tuple(x.ravel().round(4)) for x in k}) == 30                           # all distinct

    torch.manual_seed(0)
    for enc in ["mit_b0", "tu-convnext_atto"]:
        base = build_model({"arch": "unet", "encoder": enc}, pretrained=False).eval()
        hp = add_highpass(copy.deepcopy(base)).eval()          # same weights + the zero-init stem
        names = [n for n, _ in hp.named_parameters() if "highpass_weight" in n]
        assert len(names) == 1 and names[0].startswith("encoder.")
        build_model({"arch": "unet", "encoder": enc, "highpass": True}, pretrained=False)  # config path
        stems = [m for m in hp.modules() if isinstance(m, HighPassStem)]
        assert len(stems) == 1
        x = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            assert torch.allclose(base(x), hp(x), atol=1e-5)       # zero-init: same output at step 0
        hp.train()
        hp(x).mean().backward()
        assert stems[0].highpass_weight.grad.abs().sum() > 0       # and it can learn
        r = stems[0].residuals(x)
        assert r.shape == (1, 90, 64, 64) and r.abs().max() <= 1


def _jpeg_with_patch():
    import io
    rng = np.random.default_rng(0)
    H, W = 384, 512
    yy, xx = np.mgrid[0:H, 0:W]
    base = np.stack([128 + 60 * np.sin(xx / 37.0 + c) * np.cos(yy / 53.0) for c in range(3)], -1)
    base = np.clip(base + rng.normal(0, 12, (H, W, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(base).save(buf, "JPEG", quality=80)
    img = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))[3:, 3:].copy()   # shifted grid
    y0, x0, s = 101, 150, 128
    img[y0:y0 + s, x0:x0 + s] = np.clip(base[y0:y0 + s, x0:x0 + s] + rng.normal(0, 3, (s, s, 3)), 0, 255).astype(np.uint8)
    m = np.zeros(img.shape[:2], bool); m[y0 + 8:y0 + s - 8, x0 + 8:x0 + s - 8] = True
    out = np.ones(img.shape[:2], bool); out[y0:y0 + s, x0:x0 + s] = False
    return img, m, out


def test_jpeg_trace_maps():
    from aigc.jpegtrace import aux_maps, colour_table_map, lattice_map
    img, inside, outside = _jpeg_with_patch()
    lat, tab = lattice_map(img), colour_table_map(img)
    assert lat[outside].mean() > 0.8 and lat[inside].mean() < 0.6
    assert tab[outside].mean() > 0.98 and tab[inside].mean() < 0.5
    a = aux_maps(img)
    assert a.shape == img.shape[:2] + (2,) and a.dtype == np.uint8
    never_jpeg = (np.random.default_rng(1).random((128, 128, 3)) * 255).astype(np.uint8)
    assert np.allclose(lattice_map(never_jpeg), 0.5)       # no trace -> no evidence, not "edited"


def test_aux_channels_stay_aligned(tmp_path):
    from aigc.jpegtrace import ensure_aux
    from aigc.rle import rle_to_mask
    df = _fake_dataset(tmp_path)
    aux = tmp_path / "aux"
    ensure_aux([(i, tmp_path) for i in df.ID], aux, workers=1)
    # overwrite the cached maps with the mask itself, then every crop/flip/rotation must keep them equal
    for r in df.itertuples():
        m = rle_to_mask(r.annotation, r.height, r.width) * 255
        Image.fromarray(np.stack([m, m], -1).astype(np.uint8), mode="LA").save(aux / f"{r.ID}.png")
    ds = TrainCrops(df, tmp_path, crop_size=64, aux_dir=aux)
    for _ in range(20):
        for i in range(len(ds)):
            x, y = ds[i]
            assert x.shape == (5, 64, 64)
            assert torch.equal((x[3] > 0).float(), y[0]) and torch.equal((x[4] > 0).float(), y[0])
    x, m, _ = FullImages(df, tmp_path, aux_dir=aux)[0]
    assert x.shape[0] == 5


def test_aux_dropout(tmp_path):
    from aigc.data import AUX_NEUTRAL
    from aigc.jpegtrace import aux_maps, ensure_aux
    df = _fake_dataset(tmp_path)
    aux = tmp_path / "aux"
    ensure_aux([(i, tmp_path) for i in df.ID], aux, workers=1)
    # the neutral lattice value is what the cache stores for an image without a JPEG trace (random noise)
    noise = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    assert (aux_maps(noise)[..., 0] == AUX_NEUTRAL[0]).all()
    neutral = torch.tensor([AUX_NEUTRAL[0] / 255 * 2 - 1, 1.0])
    on = TrainCrops(df, tmp_path, crop_size=64, aux_dir=aux, aux_dropout=1.0)
    off = TrainCrops(df, tmp_path, crop_size=64, aux_dir=aux, aux_dropout=0.0)
    for _ in range(5):
        x, y = on[0]
        assert torch.allclose(x[3], neutral[0].expand_as(x[3]), atol=1e-6) and torch.equal(x[4], torch.ones_like(x[4]))
        assert y.sum() >= 0   # label untouched (shape/type)
        x, _ = off[0]
        assert not torch.equal(x[4], torch.ones_like(x[4]))   # random-noise image: colour table not all 1
    # no dropout at evaluation time
    assert not torch.equal(TrainCrops(df, tmp_path, crop_size=64, aux_dir=aux, aux_dropout=1.0,
                                      augment=False)[0][0][4], torch.ones(64, 64))


def test_extra_input_stem():
    import copy
    from aigc.highpass import add_extra_inputs
    for enc in ["mit_b0", "tu-convnext_atto"]:
        base = build_model({"arch": "unet", "encoder": enc}, pretrained=False).eval()
        ex = add_extra_inputs(copy.deepcopy(base), 2).eval()
        x = torch.randn(1, 5, 64, 64)
        with torch.no_grad():
            assert torch.allclose(base(x[:, :3]), ex(x), atol=1e-5)    # zero-init: RGB model at step 0
        ex.train(); ex(x).mean().backward()
        w = [p for n, p in ex.named_parameters() if "extra_weight" in n]
        assert len(w) == 1 and w[0].grad.abs().sum() > 0
        build_model({"arch": "unet", "encoder": enc, "extra_in": 2}, pretrained=False)
