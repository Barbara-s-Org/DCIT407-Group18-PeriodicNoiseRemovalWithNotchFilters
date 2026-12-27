import numpy as np

from src.batch_eval import CSV_COLUMNS, _make_noisy, run_batch
from src.compare_manual_auto import ideal_auto
from src.compare_v1 import (
    AUTO_NOTCH_DEFAULTS, NOTCH_RADIUS, auto_notch_v1, make_example, make_scatter, v1_methods,
)
from src.detect import auto_notch


def _clean(size=128):
    """Smooth image with no periodic content, values well inside 0..255."""
    y, x = np.mgrid[0:size, 0:size]
    return 90 + 0.4 * x + 40 * np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / 600)


COMPONENTS = [(20, 0, 30)]


def test_defaults_follow_auto_notch_signature():
    assert NOTCH_RADIUS == AUTO_NOTCH_DEFAULTS["notch_radius"]
    assert set(AUTO_NOTCH_DEFAULTS) == {"dc_radius", "min_distance", "threshold_rel",
                                        "notch_radius"}


def test_auto_notch_v1_is_exactly_auto_notch():
    noisy = _make_noisy(_clean(), COMPONENTS)
    method = auto_notch_v1()
    assert np.array_equal(method["run"](noisy, COMPONENTS), auto_notch(noisy.astype(float)))
    assert method["detection"] == "auto_notch"
    assert method["params"].startswith(f"r={NOTCH_RADIUS};spectrum=log")


def test_auto_notch_equals_log_detection_plus_ideal_mask():
    noisy = _make_noisy(_clean(), COMPONENTS)
    expected = ideal_auto(NOTCH_RADIUS, "log")["run"](noisy, COMPONENTS)
    assert np.allclose(auto_notch_v1()["run"](noisy, COMPONENTS), expected)


def test_v1_methods_share_one_radius_and_shared_columns():
    methods = v1_methods(4)
    assert [m["detection"] for m in methods] == ["manual", "auto_notch", "auto_mag"]
    assert all(m["params"].startswith("r=4") for m in methods)
    rows = run_batch({"S1": _clean()}, {"N1": COMPONENTS}, methods, repeats=1)
    assert [r["detection"] for r in rows] == ["none", "manual", "auto_notch", "auto_mag"]
    assert all(set(r) == set(CSV_COLUMNS) for r in rows)


def test_figures_are_written(tmp_path):
    images = {"S1": _clean().astype(np.uint8)}
    rows = run_batch(images, {"N1": COMPONENTS}, v1_methods(), repeats=1)
    scatter = make_scatter(rows, tmp_path / "scatter.png")
    assert scatter.stat().st_size > 0
    example = make_example(images, "S1", "N1", NOTCH_RADIUS, tmp_path / "example.png",
                           noise_settings={"N1": COMPONENTS})
    assert example.stat().st_size > 0
