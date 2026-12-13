import csv

import numpy as np

from src.bw_gauss_tuning import (
    CSV_COLUMNS,
    apply_notch_filter,
    butterworth_manual,
    gaussian_manual,
    tune_filters,
    write_results,
)


def test_apply_notch_filter_preserves_shape_and_clips_output():
    image = np.full((32, 32), 120, dtype=np.uint8)
    restored = apply_notch_filter(image, np.ones(image.shape))
    assert restored.shape == image.shape
    assert restored.dtype.kind == "f"
    assert np.allclose(restored, 120)
    assert restored.min() >= 0 and restored.max() <= 255


def test_manual_methods_return_clipped_images_and_record_parameters():
    clean = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
    components = [(8, 0, 20)]
    noisy = clean.astype(float) + 20 * np.sin(2 * np.pi * 8 * np.arange(64)[None, :] / 64)
    for method in (butterworth_manual(radius=3, order=2), gaussian_manual(sigma=3)):
        restored = method["run"](noisy, components)
        assert restored.shape == clean.shape
        assert restored.min() >= 0 and restored.max() <= 255
        assert method["params"]


def test_tuning_runs_all_images_settings_and_candidate_parameters(tmp_path):
    # Tiny deterministic image keeps the unit test quick while exercising both methods.
    y, x = np.mgrid[:32, :32]
    image = (100 + 30 * np.sin(2 * np.pi * x / 32)).astype(np.uint8)
    rows, winners = tune_filters(
        images={"T1": image}, butterworth_orders=(1, 2), gaussian_sigmas=(2.0,),
        radius=2, repeats=1,
    )
    assert len(rows) == 1 * 2 * (1 + 3)
    assert set(winners) == {"butterworth", "gaussian"}
    assert all(row["psnr"] > 0 for row in rows)
    output = tmp_path / "results" / "tuning.csv"
    write_results(rows, output)
    with output.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == CSV_COLUMNS
        assert len(list(reader)) == len(rows)
