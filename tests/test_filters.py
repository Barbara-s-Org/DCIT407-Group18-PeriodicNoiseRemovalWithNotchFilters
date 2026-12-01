import numpy as np
import pytest

from src.filters import ideal_notch_mask


def test_ideal_notch_rejects_center_and_symmetric_partner():
    shape = (21, 21)
    center = (7, 5)
    symmetric = (2 * (shape[0] // 2) - center[0],
                 2 * (shape[1] // 2) - center[1])
    mask = ideal_notch_mask(shape, [center], radius=2)

    assert mask.shape == shape
    assert mask[center] == 0.0
    assert mask[symmetric] == 0.0
    assert mask[0, 0] == 1.0
    assert set(np.unique(mask)).issubset({0.0, 1.0})


def test_ideal_notch_radius_boundary_is_rejected():
    mask = ideal_notch_mask((15, 15), [(7, 7)], radius=2)
    assert mask[7, 9] == 0.0
    assert mask[7, 10] == 1.0


def test_ideal_notch_accepts_empty_centers():
    mask = ideal_notch_mask((8, 10), [], radius=2)
    assert np.all(mask == 1.0)


def test_ideal_notch_rejects_negative_radius():
    with pytest.raises(ValueError):
        ideal_notch_mask((8, 8), [(3, 3)], radius=-1)
