import numpy as np
import pytest

from src.noise import (NOISE_SETTINGS, add_moire, add_multi_frequency, add_stripes, draw_phases,
                       make_noisy, spike_offsets, stripe_uv)


def _sample_image(size=512):
    """Smooth gradient plus a blob, values well inside 0..255 (no clipping)."""
    y, x = np.mgrid[0:size, 0:size]
    blob = 60 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * (size / 6) ** 2))
    return (80 + 0.1 * x + blob).astype(np.uint8)


def _psnr(clean, noisy):
    mse = np.mean((clean.astype(float) - noisy.astype(float)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


def _spike_offsets(noise, count):
    """(row, col) offsets from the centre of the `count` strongest FFT peaks."""
    F = np.abs(np.fft.fftshift(np.fft.fft2(noise)))
    rows, cols = noise.shape
    idx = np.argsort(F.ravel())[::-1][:count]
    return {(int(i // cols) - rows // 2, int(i % cols) - cols // 2) for i in idx}


def test_returns_uint8_same_shape_and_leaves_input_alone():
    clean = _sample_image()
    before = clean.copy()
    noisy = add_stripes(clean, freq=40, angle=0, amplitude=20, seed=407)
    assert noisy.shape == clean.shape
    assert noisy.dtype == np.uint8
    np.testing.assert_array_equal(clean, before)


def test_clip_false_returns_float_and_unclipped_values():
    clean = np.full((64, 64), 250, dtype=np.uint8)
    noisy = add_stripes(clean, freq=4, angle=0, amplitude=20, seed=0, clip=False)
    assert noisy.dtype == np.float64
    assert noisy.max() > 255


def test_stripe_uv_matches_experiment_plan_table():
    assert stripe_uv(40, 0) == (40, 0)
    assert stripe_uv(48 * np.sqrt(2), 45) == (48, 48)
    assert stripe_uv(64, 90) == (0, 64)


def test_angle_0_gives_vertical_and_90_gives_horizontal_stripes():
    flat = np.zeros((128, 128))
    vertical = add_stripes(flat, 8, 0, 10, seed=1, clip=False)
    horizontal = add_stripes(flat, 8, 90, 10, seed=1, clip=False)
    # Vertical stripes: every row is the same. Horizontal stripes: every column is the same.
    np.testing.assert_allclose(vertical, np.tile(vertical[0], (128, 1)))
    np.testing.assert_allclose(horizontal, np.tile(horizontal[:, :1], (1, 128)))


def test_same_seed_is_reproducible_and_different_seed_changes_phase():
    clean = _sample_image(128)
    a = add_stripes(clean, 10, 30, 15, seed=407)
    b = add_stripes(clean, 10, 30, 15, seed=407)
    c = add_stripes(clean, 10, 30, 15, seed=408)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_n1_psnr_is_about_25_db():
    # docs/experiments.md: N1 noisy PSNR should be close to 25 dB.
    clean = _sample_image()
    noisy = add_stripes(clean, freq=40, angle=0, amplitude=20, seed=407)
    assert _psnr(clean, noisy) == pytest.approx(25.1, abs=0.3)


def test_n1_spikes_are_at_ground_truth_positions():
    noise = add_stripes(np.zeros((512, 512)), 40, 0, 20, seed=407, clip=False)
    assert _spike_offsets(noise, 2) == {(0, 40), (0, -40)}


def test_n2_spikes_are_at_ground_truth_positions():
    rng = np.random.default_rng(407)
    noise = add_stripes(np.zeros((512, 512)), 48 * np.sqrt(2), 45, 25, seed=rng, clip=False)
    noise = add_stripes(noise, 64, 90, 25, seed=rng, clip=False)
    assert _spike_offsets(noise, 4) == {(48, 48), (-48, -48), (64, 0), (-64, 0)}


def test_colour_image_gets_same_stripes_on_every_channel():
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    noisy = add_stripes(rgb, 4, 0, 20, seed=0)
    assert noisy.shape == rgb.shape
    np.testing.assert_array_equal(noisy[..., 0], noisy[..., 1])
    np.testing.assert_array_equal(noisy[..., 0], noisy[..., 2])


def test_rejects_1d_input():
    with pytest.raises(ValueError):
        add_stripes(np.zeros(10), 1, 0, 1)


@pytest.mark.parametrize("setting, calls", [
    ("N1", [(40, 0, 20)]),
    ("N2", [(48 * np.sqrt(2), 45, 25), (64, 90, 25)]),
])
def test_matches_batch_eval_placeholder(setting, calls):
    """add_stripes reproduces batch_eval._make_noisy exactly, so it can replace it."""
    pytest.importorskip("skimage")
    from src.batch_eval import NOISE_SETTINGS, _make_noisy

    clean = _sample_image()
    rng = np.random.default_rng(407)
    noisy = clean
    for freq, angle, amplitude in calls:
        noisy = add_stripes(noisy, freq, angle, amplitude, seed=rng, clip=False)
    noisy = np.clip(np.round(noisy), 0, 255).astype(np.uint8)

    np.testing.assert_array_equal(noisy, _make_noisy(clean, NOISE_SETTINGS[setting], seed=407))


# ----- Sprint 2: moire-like and multi-frequency noise -----

def test_multi_frequency_n2_equals_two_add_stripes_calls():
    clean = _sample_image()
    rng = np.random.default_rng(407)
    expected = add_stripes(clean, 48 * np.sqrt(2), 45, 25, seed=rng, clip=False)
    expected = add_stripes(expected, 64, 90, 25, seed=rng, clip=False)
    expected = np.clip(np.round(expected), 0, 255).astype(np.uint8)
    np.testing.assert_array_equal(add_multi_frequency(clean, NOISE_SETTINGS["N2"], seed=407), expected)


def test_add_moire_reproduces_n2():
    clean = _sample_image()
    np.testing.assert_array_equal(add_moire(clean, 48 * np.sqrt(2), 45, 64, 90, 25, seed=407),
                                  make_noisy(clean, "N2"))


def test_multi_frequency_clips_once_after_summing():
    # Two waves that cancel exactly: clipping each one separately would leave a residue.
    clean = np.full((64, 64), 250, dtype=np.uint8)
    wave = add_multi_frequency(np.zeros((64, 64)), [(4, 0, 20)], seed=0, clip=False)
    both = add_multi_frequency(clean, [(4, 0, 20)], seed=0, clip=False) - wave
    np.testing.assert_allclose(both, clean)
    assert add_multi_frequency(clean, [(4, 0, 20), (8, 0, 20)], seed=0).dtype == np.uint8


@pytest.mark.parametrize("setting", list(NOISE_SETTINGS))
def test_every_setting_puts_spikes_at_ground_truth(setting):
    components = NOISE_SETTINGS[setting]
    noise = add_multi_frequency(np.zeros((512, 512)), components, seed=407, clip=False)
    expected = set(spike_offsets(components))
    assert _spike_offsets(noise, len(expected)) == expected


def test_spike_offsets_match_experiment_plan():
    assert spike_offsets(NOISE_SETTINGS["N1"]) == [(0, 40), (0, -40)]
    assert set(spike_offsets(NOISE_SETTINGS["N2"])) == {(48, 48), (-48, -48), (64, 0), (-64, 0)}


def test_n3_spikes_do_not_overlap_n1_or_n2():
    n3 = set(spike_offsets(NOISE_SETTINGS["N3"]))
    others = set(spike_offsets(NOISE_SETTINGS["N1"])) | set(spike_offsets(NOISE_SETTINGS["N2"]))
    assert n3.isdisjoint(others)
    assert len(n3) == 6


@pytest.mark.parametrize("setting, target_db", [("N1", 25.1), ("N2", 20.2), ("N3", 22.9)])
def test_psnr_of_each_setting(setting, target_db):
    # RMS of k sines of amplitude A is A*sqrt(k/2); N3: 15*sqrt(3/2) -> 22.9 dB.
    clean = _sample_image()
    assert _psnr(clean, make_noisy(clean, setting)) == pytest.approx(target_db, abs=0.3)


@pytest.mark.parametrize("setting", list(NOISE_SETTINGS))
def test_make_noisy_is_reproducible_from_seed(setting):
    clean = _sample_image(128)
    a = make_noisy(clean, setting, seed=407)
    b = make_noisy(clean, setting, seed=407)
    c = make_noisy(clean, setting, seed=1)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_draw_phases_are_the_phases_actually_used():
    phases = draw_phases(2, seed=407)
    y, x = np.mgrid[0:64, 0:64]
    expected = (10 * np.sin(2 * np.pi * (3 * x / 64) + phases[0])
                + 10 * np.sin(2 * np.pi * (5 * y / 64) + phases[1]))
    got = add_multi_frequency(np.zeros((64, 64)), [(3, 0, 10), (0, 5, 10)], seed=407, clip=False)
    np.testing.assert_allclose(got, expected, atol=1e-9)


@pytest.mark.parametrize("setting", ["N1", "N2"])
def test_make_noisy_matches_batch_eval(setting):
    pytest.importorskip("skimage")
    from src.batch_eval import NOISE_SETTINGS as BATCH_SETTINGS, _make_noisy

    clean = _sample_image()
    np.testing.assert_array_equal(make_noisy(clean, setting),
                                  _make_noisy(clean, BATCH_SETTINGS[setting], seed=407))


def test_bad_inputs_raise_value_error():
    with pytest.raises(ValueError):
        make_noisy(_sample_image(64), "N9")
    with pytest.raises(ValueError):
        add_multi_frequency(_sample_image(64), [])
    with pytest.raises(ValueError):
        add_multi_frequency(_sample_image(64), [(1, 2)])
