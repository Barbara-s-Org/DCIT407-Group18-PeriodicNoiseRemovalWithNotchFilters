import time

import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio

from src.metrics import evaluate, mse, psnr, ssim, timed


def _sample_image(size=128):
    """Smooth gradient plus a blob, values well inside 0..255 (no clipping)."""
    y, x = np.mgrid[0:size, 0:size]
    blob = 60 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 6) ** 2))
    return 80 + 0.5 * x + blob


def _add_stripes(img, u=16, amplitude=20.0):
    """Vertical stripes with a whole number of cycles per image (docs/experiments.md)."""
    _, x = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    return img + amplitude * np.sin(2 * np.pi * u * x / img.shape[1])


def test_identical_images_give_infinite_psnr_and_ssim_one():
    clean = _sample_image()
    assert psnr(clean, clean) == float("inf")
    assert ssim(clean, clean) == pytest.approx(1.0)


def test_psnr_matches_formula_for_constant_offset():
    clean = _sample_image()
    # Offset of 10 everywhere -> MSE = 100 -> PSNR = 10*log10(255^2 / 100) ~= 28.13 dB
    assert mse(clean, clean + 10) == pytest.approx(100.0)
    assert psnr(clean, clean + 10) == pytest.approx(10 * np.log10(255 ** 2 / 100))


def test_psnr_agrees_with_skimage():
    clean = _sample_image()
    noisy = _add_stripes(clean)
    expected = peak_signal_noise_ratio(clean, noisy, data_range=255)
    assert psnr(clean, noisy) == pytest.approx(expected)


def test_stripe_noise_matches_theory():
    # A sine of amplitude A has RMS A/sqrt(2), so A=20 gives 20*log10(255/14.14) ~= 25.1 dB,
    # the "noisy" baseline for setting N1 in docs/experiments.md.
    clean = _sample_image()
    noisy = _add_stripes(clean, amplitude=20.0)
    assert psnr(clean, noisy) == pytest.approx(20 * np.log10(255 / (20 / np.sqrt(2))), abs=0.01)
    assert ssim(clean, noisy) < 0.9


def test_denoised_scores_higher_than_noisy():
    clean = _sample_image()
    noisy = _add_stripes(clean, amplitude=30.0)
    better = _add_stripes(clean, amplitude=5.0)
    assert psnr(clean, better) > psnr(clean, noisy)
    assert ssim(clean, better) > ssim(clean, noisy)


def test_test_image_is_clipped_to_0_255():
    clean = np.full((32, 32), 255.0)
    overshoot = np.full((32, 32), 300.0)  # e.g. ringing after the inverse FFT
    assert psnr(clean, overshoot) == float("inf")


def test_uint8_and_float_inputs_give_same_result():
    clean = np.round(_sample_image()).astype(np.uint8)
    noisy = np.clip(np.round(_add_stripes(clean.astype(float))), 0, 255).astype(np.uint8)
    assert psnr(clean, noisy) == pytest.approx(psnr(clean.astype(float), noisy.astype(float)))
    assert ssim(clean, noisy) == pytest.approx(ssim(clean.astype(float), noisy.astype(float)))


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(np.zeros((10, 10)), np.zeros((10, 12)))
    with pytest.raises(ValueError):
        ssim(np.zeros((10, 10)), np.zeros((12, 10)))


def test_evaluate_returns_both_metrics():
    clean = _sample_image()
    scores = evaluate(clean, _add_stripes(clean))
    assert set(scores) == {"psnr", "ssim"}
    assert scores["psnr"] == pytest.approx(psnr(clean, _add_stripes(clean)))


def test_timed_returns_result_and_seconds():
    result, seconds = timed(lambda a, b=0: a + b, 2, b=3)
    assert result == 5
    assert seconds >= 0.0


def test_timed_reports_median_of_repeats():
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.01)
        return "done"

    result, seconds = timed(slow, repeats=3)
    assert result == "done"
    assert len(calls) == 3
    assert 0.005 < seconds < 0.5


def test_timed_rejects_zero_repeats():
    with pytest.raises(ValueError):
        timed(lambda: None, repeats=0)
