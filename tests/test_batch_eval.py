import csv

import numpy as np

from src.batch_eval import (
    CSV_COLUMNS, NOISE_SETTINGS, _make_noisy, ideal_manual, load_test_image,
    run_batch, spike_centers, write_csv,
)


def _clean(size=64):
    y, x = np.mgrid[0:size, 0:size]
    return 100 + 0.5 * x + 20 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / 200)


def test_spike_centers_match_experiment_plan():
    # Ground-truth spikes from docs/experiments.md, section 2 (512 x 512).
    assert spike_centers((512, 512), NOISE_SETTINGS["N1"]) == [(256, 296)]
    assert spike_centers((512, 512), NOISE_SETTINGS["N2"]) == [(304, 304), (320, 256)]


def test_noise_is_reproducible_and_uint8():
    clean = _clean()
    a = _make_noisy(clean, [(8, 0, 20)], seed=407)
    b = _make_noisy(clean, [(8, 0, 20)], seed=407)
    assert a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _make_noisy(clean, [(8, 0, 20)], seed=1))


def test_noise_spike_is_where_spike_centers_says():
    clean = np.full((64, 64), 128.0)
    components = [(8, 4, 30)]
    noisy = _make_noisy(clean, components).astype(float)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(noisy - noisy.mean())))
    peak = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    partner = (64 - spike_centers((64, 64), components)[0][0],
               64 - spike_centers((64, 64), components)[0][1])
    assert peak in {spike_centers((64, 64), components)[0], partner}


def test_run_batch_rows_and_improvement():
    images = {"A": _clean(), "B": _clean() * 0.8}
    settings = {"S": [(8, 0, 20)]}
    rows = run_batch(images, settings, [ideal_manual(radius=1)], repeats=1)

    assert len(rows) == 2 * 1 * 2  # images x settings x (baseline + 1 method)
    assert all(list(r) == CSV_COLUMNS for r in rows)
    baseline, filtered = rows[0], rows[1]
    assert (baseline["method"], baseline["detection"]) == ("noisy", "none")
    assert (filtered["method"], filtered["detection"], filtered["params"]) == ("ideal", "manual", "r=1")
    assert filtered["psnr"] > baseline["psnr"] + 10
    assert filtered["ssim"] > baseline["ssim"]
    assert filtered["time_s"] >= 0


def test_write_csv_uses_shared_columns(tmp_path):
    rows = run_batch({"A": _clean()}, {"S": [(8, 0, 20)]}, [ideal_manual(1)], repeats=1)
    out = tmp_path / "sub" / "batch.csv"
    write_csv(rows, out)
    with out.open(newline="", encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert list(read[0]) == CSV_COLUMNS
    assert len(read) == len(rows)


def test_page_image_is_resized_to_512():
    img = load_test_image("page")
    assert img.shape == (512, 512) and img.dtype == np.uint8
