import csv

import numpy as np
from PIL import Image

from src.generate_noisy import METADATA_COLUMNS, check, generate, load_gray, pixels_sha256
from src.noise import NOISE_SETTINGS, make_noisy


def _write_clean(folder, n=2, size=64):
    folder.mkdir()
    rng = np.random.default_rng(0)
    for i in range(1, n + 1):
        img = rng.integers(30, 220, (size, size), dtype=np.uint8)
        Image.fromarray(img).save(folder / f"clean_{i:03d}.png")


def test_generate_writes_every_image_and_metadata(tmp_path):
    _write_clean(tmp_path / "clean")
    rows = generate(tmp_path / "clean", tmp_path / "noisy")

    assert len(rows) == 2 * len(NOISE_SETTINGS)
    with (tmp_path / "noisy" / "metadata.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == METADATA_COLUMNS
        stored = list(reader)
    assert [r["noisy_file"] for r in stored] == [
        f"clean_{i:03d}_{s}.png" for i in (1, 2) for s in NOISE_SETTINGS]

    row = stored[0]
    clean = load_gray(tmp_path / "clean" / row["clean_file"])
    noisy = load_gray(tmp_path / "noisy" / row["noisy_file"])
    np.testing.assert_array_equal(noisy, make_noisy(clean, row["noise_setting"], 407))
    assert row["pixels_sha256"] == pixels_sha256(noisy)
    assert row["seed"] == "407"


def test_check_passes_on_fresh_output_and_catches_tampering(tmp_path):
    _write_clean(tmp_path / "clean", n=1)
    generate(tmp_path / "clean", tmp_path / "noisy", settings=["N1", "N3"])
    assert check(tmp_path / "clean", tmp_path / "noisy") == []

    path = tmp_path / "noisy" / "clean_001_N3.png"
    img = load_gray(path)
    img[0, 0] ^= 1
    Image.fromarray(img).save(path)
    (tmp_path / "noisy" / "clean_001_N1.png").unlink()

    problems = check(tmp_path / "clean", tmp_path / "noisy")
    assert len(problems) == 2
    assert any("missing" in p for p in problems)
    assert any("differ" in p for p in problems)
