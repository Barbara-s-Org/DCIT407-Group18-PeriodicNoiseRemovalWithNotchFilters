import numpy as np
import pytest

from src.batch_eval import CSV_COLUMNS, _make_noisy, run_batch
from src.metrics import psnr
from src.v1_table import load_subset, make_method, summarise, to_markdown, v1_methods

# Small noise settings that fit a 128 x 128 image (the real ones are for 512 x 512).
SETTINGS = {"S": [(20, 0, 30)]}


def _clean(size=128):
    y, x = np.mgrid[0:size, 0:size]
    return 90 + 0.4 * x + 40 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / 600)


def test_v1_methods_cover_three_filters_and_both_detections():
    names = [(m["name"], m["detection"]) for m in v1_methods()]
    assert len(names) == len(set(names)) == 7
    for filt in ("ideal", "butterworth", "gaussian"):
        assert (filt, "manual") in names and (filt, "auto_mag") in names
    assert ("ideal", "auto_log") in names


def test_make_method_rejects_unknown_names():
    with pytest.raises(ValueError):
        make_method("median", "manual")
    with pytest.raises(ValueError):
        make_method("ideal", "psychic")


@pytest.mark.parametrize("filter_name", ["ideal", "butterworth", "gaussian"])
def test_manual_and_auto_mag_both_remove_the_noise(filter_name):
    clean = _clean()
    methods = [make_method(filter_name, "manual"), make_method(filter_name, "auto_mag")]
    rows = run_batch({"A": clean}, SETTINGS, methods, repeats=1)
    baseline, manual, auto = rows
    assert baseline["method"] == "noisy"
    assert manual["psnr"] > baseline["psnr"] + 8
    assert auto["psnr"] > baseline["psnr"] + 8
    assert auto["detection"] == "auto_mag"


def test_summarise_means_gain_and_worse_count():
    def row(img, method, p, detection="manual"):
        return {"image_id": img, "noise_setting": "S", "method": method,
                "detection": "none" if method == "noisy" else detection,
                "psnr": p, "ssim": 0.5, "time_s": 0.0, "params": ""}

    rows = [row("a", "noisy", 20), row("a", "ideal", 30),
            row("b", "noisy", 25), row("b", "ideal", 20)]  # ideal is worse than noisy on b
    summary = summarise(rows).set_index("method")
    assert summary.loc["noisy", "psnr"] == pytest.approx(22.5)
    assert summary.loc["ideal", "psnr"] == pytest.approx(25.0)
    assert summary.loc["ideal", "gain_db"] == pytest.approx(2.5)  # mean of +10 and -5
    assert summary.loc["ideal", "worse"] == 1
    assert list(summarise(rows)["method"]) == ["noisy", "ideal"]  # baseline listed first
    assert "| ideal | manual |" in to_markdown(summarise(rows))


def test_rows_use_shared_columns_and_scores_are_consistent():
    clean = _clean()
    rows = run_batch({"A": clean}, SETTINGS, [make_method("gaussian", "manual")], repeats=1)
    assert all(list(r) == CSV_COLUMNS for r in rows)
    noisy = _make_noisy(clean, SETTINGS["S"])
    assert rows[0]["psnr"] == pytest.approx(psnr(clean, noisy), abs=0.01)  # CSV rounds to 2 dp


def test_load_subset_takes_first_n_sorted_and_checks_count(tmp_path):
    from skimage import io
    for name in ("clean_003", "clean_001", "clean_002"):
        io.imsave(tmp_path / f"{name}.png", np.full((16, 16), 100, dtype=np.uint8),
                  check_contrast=False)
    assert list(load_subset(2, tmp_path)) == ["clean_001", "clean_002"]
    with pytest.raises(ValueError):
        load_subset(5, tmp_path)
