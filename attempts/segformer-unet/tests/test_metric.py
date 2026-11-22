import numpy as np
import torch

from aigc.metric import binarize, competition_score, image_score, scores_at_thresholds


def test_rules():
    z = np.zeros((4, 4), np.uint8)
    g = z.copy(); g[:2, :2] = 1
    p = z.copy(); p[:2, :] = 1
    assert image_score(z, z) == (1.0, 1.0)
    assert image_score(z, g) == (0.0, 0.0)
    assert image_score(g, z) == (0.0, 0.0)
    assert image_score(p, g) == (0.5, 1.0)
    assert abs(competition_score([p, z], [g, z]) - (0.7 * 0.75 + 0.3 * 1.0)) < 1e-9


def test_torch_matches_numpy():
    rng = np.random.default_rng(1)
    prob = rng.random((32, 40)).astype(np.float32)
    gt = (rng.random((32, 40)) < 0.3).astype(np.uint8)
    ious, recs = scores_at_thresholds(torch.from_numpy(prob), torch.from_numpy(gt), [0.3, 0.5, 0.7],
                                      never_empty=False)
    for t, i, r in zip([0.3, 0.5, 0.7], ious, recs):
        ei, er = image_score(prob >= t, gt)
        assert abs(i - ei) < 1e-6 and abs(r - er) < 1e-6


def test_never_empty_fallback():
    prob = torch.full((8, 8), 0.1); prob[2, 3] = 0.3
    m = binarize(prob, 0.5)
    assert m.sum() == 1 and m[2, 3]
