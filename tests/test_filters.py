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


def test_butterworth_mask_has_symmetric_notches_and_smooth_values():
    from src.filters import butterworth_notch_mask

    shape = (21, 21)
    center = (7, 5)
    partner = (2 * (shape[0] // 2) - center[0], 2 * (shape[1] // 2) - center[1])
    mask = butterworth_notch_mask(shape, [center], radius=2, order=2)
    assert mask.shape == shape
    assert mask[center] == pytest.approx(0.0)
    assert mask[partner] == pytest.approx(0.0)
    assert np.all((mask >= 0) & (mask <= 1))
    assert mask[7, 7] < mask[7, 9] < mask[7, 12]


def test_gaussian_mask_has_symmetric_notches_and_smooth_values():
    from src.filters import gaussian_notch_mask

    shape = (21, 21)
    center = (7, 5)
    partner = (2 * (shape[0] // 2) - center[0], 2 * (shape[1] // 2) - center[1])
    mask = gaussian_notch_mask(shape, [center], sigma=2)
    assert mask.shape == shape
    assert mask[center] == pytest.approx(0.0)
    assert mask[partner] == pytest.approx(0.0)
    assert np.all((mask >= 0) & (mask <= 1))
    assert mask[7, 7] < mask[7, 9] < mask[7, 12]


def test_butterworth_and_gaussian_reject_invalid_parameters():
    from src.filters import butterworth_notch_mask, gaussian_notch_mask

    with pytest.raises(ValueError):
        butterworth_notch_mask((8, 8), [], radius=0, order=2)
    with pytest.raises(ValueError):
        butterworth_notch_mask((8, 8), [], radius=2, order=0)
    with pytest.raises(ValueError):
        gaussian_notch_mask((8, 8), [], sigma=0)
