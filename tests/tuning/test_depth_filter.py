import numpy as np
import pytest

from reconstruct_anything.tuning.depth_filter import emulate_filter, filter_keeps


def test_emulation_matches_alicevision_rule() -> None:
    depth = np.array([[1.0, 1.0, 1.0, 1.0, -1.0]], dtype=np.float32)
    sim = np.array([[0.5, 0.5, 1.5, 1.5, 0.5]], dtype=np.float32)
    nmod = np.array([[1, 3, 1, 4, 9]], dtype=np.int32)
    d, s = emulate_filter(depth, sim, nmod, min_cc=3, min_cc_low=4)
    # strong, nmod 1 < 2 -> dropped; strong, nmod 3 -> kept; weak, nmod 1 -> dropped;
    # weak promoted (nmod 4 >= 3) then strong with nmod 4 >= 2 -> kept, sim lowered by 2
    assert (d > 0).tolist() == [[False, True, False, True, False]]
    assert s[0, 3] == pytest.approx(-0.5)


def test_emulation_does_not_change_its_inputs() -> None:
    depth = np.ones((1, 2), dtype=np.float32)
    sim = np.array([[0.5, 1.5]], dtype=np.float32)
    nmod = np.zeros((1, 2), dtype=np.int32)
    emulate_filter(depth, sim, nmod, min_cc=3, min_cc_low=4)
    assert depth.tolist() == [[1.0, 1.0]] and sim.tolist() == [[0.5, 1.5]]


@pytest.mark.parametrize("seed", range(10))
def test_filter_keeps_agrees_with_emulation(seed: int) -> None:
    rng = np.random.default_rng(seed)
    sim = rng.uniform(-1.0, 3.0, size=5000).astype(np.float32)
    nmod = rng.integers(0, 12, size=5000).astype(np.int32)
    depth = np.ones_like(sim)
    for min_cc in range(7):
        for min_cc_low in range(7):
            d, _ = emulate_filter(depth, sim, nmod, min_cc, min_cc_low)
            assert np.array_equal(filter_keeps(sim, nmod, min_cc, min_cc_low), d > 0)
