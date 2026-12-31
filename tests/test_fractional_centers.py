import numpy as np
from src.filters import _notch_centers, ideal_notch_mask


def test_nearest_bin_and_its_reflection():
    centers = [(10.8, 10.8)]
    expected = {(11, 11), (21, 21)}
    mask = ideal_notch_mask((32, 32), centers, 0)
    assert set(map(tuple, np.argwhere(mask == 0))) == expected
    assert _notch_centers((32, 32), centers) == expected
