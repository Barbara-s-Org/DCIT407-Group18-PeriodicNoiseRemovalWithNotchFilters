from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.fourier import apply_mask, fft2c, ifft2c, log_magnitude, log_spectrum

CLEAN_IMAGE = Path(__file__).resolve().parent.parent / "data" / "clean" / "clean_001.png"


def _sample_image(size=128):
    """Smooth gradient plus a blob, values on the 0..255 scale."""
    y, x = np.mgrid[0:size, 0:size]
    blob = 60 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 6) ** 2))
    return 80 + 0.5 * x + blob


def test_round_trip_returns_the_image():
    img = _sample_image()
    assert np.allclose(ifft2c(fft2c(img)), img)


@pytest.mark.skipif(not CLEAN_IMAGE.exists(), reason="dataset image not available")
def test_round_trip_on_real_image():
    img = np.asarray(Image.open(CLEAN_IMAGE).convert("L"))
    restored = ifft2c(fft2c(img))
    assert np.allclose(restored, img)
    assert np.array_equal(np.clip(np.round(restored), 0, 255).astype(np.uint8), img)


@pytest.mark.parametrize("shape", [(64, 64), (63, 80), (65, 33)])
def test_round_trip_odd_and_even_shapes(shape):
    img = np.random.default_rng(0).uniform(0, 255, size=shape)
    assert np.allclose(ifft2c(fft2c(img)), img)


@pytest.mark.parametrize("shape", [(64, 64), (63, 81)])
def test_dc_term_is_at_the_centre(shape):
    img = np.full(shape, 7.0)
    F = fft2c(img)
    centre = (shape[0] // 2, shape[1] // 2)
    assert F[centre] == pytest.approx(7.0 * img.size)
    assert np.argmax(np.abs(F)) == np.ravel_multi_index(centre, shape)


def test_stripes_show_up_as_symmetric_peaks():
    size, u = 128, 16
    _, x = np.mgrid[0:size, 0:size]
    img = 100 + 20 * np.sin(2 * np.pi * u * x / size)
    spec = log_spectrum(img)
    spec[size // 2, size // 2] = 0  # ignore DC
    peaks = np.argwhere(spec > spec.max() - 1e-9)
    assert sorted(map(tuple, peaks)) == [(64, 64 - u), (64, 64 + u)]


def test_log_magnitude_is_log1p_abs():
    F = np.array([[0, 3 + 4j], [-1, 1j]])
    assert np.allclose(log_magnitude(F), np.log1p([[0, 5], [1, 1]]))


def test_all_pass_mask_keeps_image_and_zero_mask_clears_it():
    img = _sample_image(64)
    assert np.allclose(apply_mask(img, np.ones(img.shape)), img)
    assert np.allclose(apply_mask(img, np.zeros(img.shape)), 0)


def test_rejects_non_2d_input():
    with pytest.raises(ValueError):
        fft2c(np.zeros((4, 4, 3)))
    with pytest.raises(ValueError):
        apply_mask(np.zeros((4, 4)), np.ones((5, 5)))


def test_plot_before_after_saves_a_2x2_figure(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from src.fourier import plot_before_after

    img = _sample_image(64)
    path = tmp_path / "fig.png"
    fig = plot_before_after(img, img, path=path)
    assert path.exists() and path.stat().st_size > 0
    assert len(fig.axes) == 4


def test_plot_before_after_zoom_crops_the_spectrum():
    import matplotlib

    matplotlib.use("Agg")
    from src.fourier import plot_before_after

    img = _sample_image(64)
    fig = plot_before_after(img, img, zoom=10)
    assert fig.axes[2].images[0].get_array().shape == (21, 21)
