import csv

import numpy as np
import pytest

from src.batch_eval import CSV_COLUMNS, _make_noisy, ideal_manual, run_batch, spike_centers
from src.compare_manual_auto import (
    DETECTION_COLUMNS, _pair_key, detect_centers, detection_rows, ideal_auto,
    score_detection, write_detection_csv,
)


def _clean(size=128):
    """Smooth image with no periodic content, values well inside 0..255."""
    y, x = np.mgrid[0:size, 0:size]
    return 90 + 0.4 * x + 40 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / 600)


COMPONENTS = [(20, 0, 30)]  # vertical stripes, 20 cycles per image


def test_pair_key_joins_spike_and_partner():
    shape = (128, 128)
    assert _pair_key((64, 84), shape) == _pair_key((64, 44), shape)
    assert _pair_key((70, 80), shape) != _pair_key((64, 84), shape)


def test_score_detection_counts_pairs_once():
    shape = (128, 128)
    truth = [(64, 84)]
    detected = [(64, 84), (64, 44), (30, 30), (98, 98)]  # true pair + one false pair
    score = score_detection(detected, truth, shape)
    assert score["true_spikes"] == 1
    assert score["found"] == 1
    assert score["missed"] == 0
    assert score["false_peaks"] == 1
    assert score["false_peak_positions"] == [(30, 30)]


def test_score_detection_tolerance_and_miss():
    shape = (128, 128)
    assert score_detection([(65, 85)], [(64, 84)], shape)["found"] == 1
    assert score_detection([(66, 84)], [(64, 84)], shape)["found"] == 0
    empty = score_detection([], [(64, 84)], shape)
    assert empty["missed"] == 1 and empty["false_peaks"] == 0


def test_detect_centers_rejects_unknown_spectrum():
    with pytest.raises(ValueError):
        detect_centers(_clean(), spectrum="power")


def test_auto_mag_finds_the_true_spike_and_matches_manual():
    clean = _clean()
    noisy = _make_noisy(clean, COMPONENTS)
    centers, _ = detect_centers(noisy, "mag")
    score = score_detection(centers, spike_centers(noisy.shape, COMPONENTS), noisy.shape)
    assert score["found"] == 1 and score["false_peaks"] == 0

    manual = ideal_manual(3)["run"](noisy, COMPONENTS)
    auto = ideal_auto(3, "mag")["run"](noisy, COMPONENTS)
    assert np.allclose(manual, auto)


def test_run_batch_rows_use_shared_columns():
    images = {"S1": _clean()}
    methods = [ideal_manual(3), ideal_auto(3, "log"), ideal_auto(3, "mag")]
    rows = run_batch(images, {"N": COMPONENTS}, methods, repeats=1)
    assert [r["detection"] for r in rows] == ["none", "manual", "auto_log", "auto_mag"]
    assert all(set(r) == set(CSV_COLUMNS) for r in rows)
    assert rows[3]["params"] == "r=3;spectrum=mag;dc=10;md=10;th=0.6"


def test_detection_csv_round_trip(tmp_path):
    rows = detection_rows({"S1": _clean()}, {"N": COMPONENTS})
    assert [r["detection"] for r in rows] == ["auto_log", "auto_mag"]
    path = tmp_path / "sub" / "det.csv"
    write_detection_csv(rows, path)
    with path.open(newline="", encoding="utf-8") as f:
        read = list(csv.DictReader(f))
    assert list(read[0]) == DETECTION_COLUMNS
    assert len(read) == 2


def test_clipped_percent_matches_make_noisy():
    from src.compare_manual_auto import clipped_percent
    clean = _clean()
    assert clipped_percent(clean, COMPONENTS) == 0.0
    dark = np.full((64, 64), 5.0)
    pct = clipped_percent(dark, [(8, 0, 20)])
    # sin < -0.25 for about 42 % of a whole period
    assert 35.0 < pct < 50.0
    noisy = _make_noisy(dark, [(8, 0, 20)])
    assert np.isclose(pct, 100.0 * np.mean(noisy == 0), atol=1.0)


def test_load_clean_images_reads_sorted_grayscale(tmp_path):
    from skimage import io
    from src.compare_manual_auto import load_clean_images, load_image_sets
    for name in ("clean_002", "clean_001"):
        io.imsave(tmp_path / f"{name}.png", np.full((16, 16), 100, dtype=np.uint8),
                  check_contrast=False)
    images = load_clean_images(tmp_path)
    assert list(images) == ["clean_001", "clean_002"]
    assert images["clean_001"].dtype == np.uint8 and images["clean_001"].shape == (16, 16)
    assert list(load_image_sets("clean", tmp_path)) == ["clean_001", "clean_002"]
    with pytest.raises(ValueError):
        load_image_sets("other", tmp_path)


def test_load_clean_images_rejects_colour_and_empty_folder(tmp_path):
    from skimage import io
    from src.compare_manual_auto import load_clean_images
    with pytest.raises(FileNotFoundError):
        load_clean_images(tmp_path)
    io.imsave(tmp_path / "rgb.png", np.zeros((8, 8, 3), dtype=np.uint8), check_contrast=False)
    with pytest.raises(ValueError):
        load_clean_images(tmp_path)


def test_make_figures_writes_clean_chart_only_for_clean_rows(tmp_path):
    from src.compare_manual_auto import make_figures
    images = {"clean_001": _clean().astype(np.uint8)}
    rows = run_batch(images, {"N1": COMPONENTS}, [ideal_manual(3), ideal_auto(3, "log")],
                     repeats=1)
    written = make_figures(images, rows, 3, tmp_path)
    assert [p.name for p in written] == ["week6_clean_psnr.png"]
    assert (tmp_path / "week6_clean_psnr.png").stat().st_size > 0
