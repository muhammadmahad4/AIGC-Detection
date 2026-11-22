import numpy as np

from aigc.rle import mask_to_rle, rle_area, rle_to_mask


def test_ta_example():
    m = np.array([[0, 0, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.uint8)
    assert mask_to_rle(m) == "5 1 7 1 9 2"
    assert (rle_to_mask("5 1 7 1 9 2", 2, 5) == m).all()


def test_round_trip_random():
    rng = np.random.default_rng(0)
    for _ in range(300):
        h, w = rng.integers(1, 50, 2)
        m = (rng.random((h, w)) < rng.random()).astype(np.uint8)
        assert (rle_to_mask(mask_to_rle(m), h, w) == m).all()


def test_full_and_edge_runs():
    m = np.ones((3, 4), dtype=np.uint8)
    assert mask_to_rle(m) == "1 12"
    assert (rle_to_mask("1 12", 3, 4) == m).all()
    m = np.zeros((3, 4), dtype=np.uint8); m[-1, -1] = 1
    assert (rle_to_mask(mask_to_rle(m), 3, 4) == m).all()


def test_empty():
    assert mask_to_rle(np.zeros((3, 3), dtype=np.uint8)) == ""
    assert rle_to_mask("", 3, 3).sum() == 0
    assert rle_to_mask(float("nan"), 3, 3).sum() == 0
    assert rle_area(float("nan")) == 0


def test_area():
    assert rle_area("5 1 7 1 9 2") == 4
