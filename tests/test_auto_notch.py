
import numpy as np
from src.detect import auto_notch


def test_auto_notch_reduces_periodic_noise():
    size = 256
    y, x = np.meshgrid(
        np.arange(size),
        np.arange(size),
        indexing="ij"
    )

    clean_img = 100.0 + 30.0 * np.sin(2 * np.pi * x / size)

    noise = 40.0 * np.cos(
        2 * np.pi * (30 * x / size + 20 * y / size)
    )

    noisy_img = clean_img + noise

    filtered_img = auto_notch(
        noisy_img,
        dc_radius=10,
        min_distance=10,
        threshold_rel=0.6,
        notch_radius=5,
    )

    original_error = np.mean((noisy_img - clean_img) ** 2)
    filtered_error = np.mean((filtered_img - clean_img) ** 2)

    assert filtered_img.shape == noisy_img.shape
    assert np.all(np.isfinite(filtered_img))
    assert filtered_error < original_error
