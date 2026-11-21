"""Self-test for the shared evaluation code:  python -m pytest evaluation -q"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from metric import competition_score, image_score  # noqa: E402
from rle import mask_to_rle, rle_problems, rle_to_mask  # noqa: E402


def test_ta_example():
    m = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.uint8)
    assert mask_to_rle(m) == "5 1 7 1 9 2"
    assert (rle_to_mask("5 1 7 1 9 2", 2, 5) == m).all()


def test_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        h, w = rng.integers(1, 40, 2)
        m = (rng.random((h, w)) < rng.random()).astype(np.uint8)
        assert (rle_to_mask(mask_to_rle(m), h, w) == m).all()
        assert rle_problems(mask_to_rle(m), h, w) == []


def test_rle_problems():
    assert rle_problems("1 5", 2, 2)            # past the end
    assert rle_problems("0 1", 2, 2)            # 0-based start
    assert rle_problems("3 1 1 1", 2, 2)        # not ascending
    assert rle_problems("1 2 3", 2, 2)          # odd count
    assert rle_problems("", 2, 2) == []


def test_metric_rules():
    z = np.zeros((4, 4), np.uint8)
    g = z.copy(); g[:2, :2] = 1
    p = z.copy(); p[:2, :] = 1
    assert image_score(z, z) == (1.0, 1.0)
    assert image_score(z, g) == (0.0, 0.0)
    assert image_score(p, g) == (0.5, 1.0)
    assert abs(competition_score([0.5, 1.0], [1.0, 1.0]) - (0.7 * 0.75 + 0.3)) < 1e-12
