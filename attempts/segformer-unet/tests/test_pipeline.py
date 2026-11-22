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
