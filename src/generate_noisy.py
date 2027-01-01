"""Generate the noisy test images and their metadata. Owner: Role 3 (issues [S2] R3, [S3] R3).

For every clean image in data/clean/ and every noise setting in src.noise.NOISE_SETTINGS
(N1 stripes, N2 moire-like, N3 multi-frequency), writes

    data/noisy/<clean name>_<setting>.png      e.g. data/noisy/clean_001_N2.png
    data/noisy/metadata.csv                    one row per noisy image

All images use seed 407 (docs/experiments.md, section 2), so the files are the same
pixels that src.batch_eval and src.v1_table build in memory.

Run from the repo root:

    python -m src.generate_noisy            # write all images and metadata.csv
    python -m src.generate_noisy --check    # regenerate in memory and compare with the files

--check exits with status 1 if any file is missing or differs by even one pixel, which
confirms the noise is reproducible from the seed on this machine.
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.metrics import psnr, ssim
from src.noise import (NOISE_DESCRIPTIONS, NOISE_SEED, NOISE_SETTINGS, add_multi_frequency,
                       draw_phases, make_noisy)

METADATA_COLUMNS = [
    "noisy_file", "clean_file", "image_id", "noise_setting", "description", "seed",
    "components", "phases", "spike_offsets", "clipped_pct", "psnr", "ssim", "pixels_sha256",
]


def load_gray(path):
    """Read an image file as a 2-D uint8 grayscale array."""
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


def pixels_sha256(img):
    """SHA-256 of the raw pixel bytes plus the shape, independent of the PNG encoder."""
    img = np.ascontiguousarray(img, dtype=np.uint8)
    return hashlib.sha256(str(img.shape).encode() + img.tobytes()).hexdigest()


def clipped_pct(clean, components, seed):
    """Percentage of pixels whose unclipped noisy value falls outside [0, 255]."""
    raw = np.round(add_multi_frequency(clean, components, seed=seed, clip=False))
    return 100.0 * np.mean((raw < 0) | (raw > 255))


def _fmt_components(components):
    return ";".join(f"({u},{v},{a})" for u, v, a in components)


def _fmt_offsets(components):
    return ";".join(f"({v},{u})" for u, v, _ in components)


def metadata_row(clean_path, noisy_name, clean, noisy, setting, seed):
    """One metadata.csv row describing how noisy was made from clean."""
    components = NOISE_SETTINGS[setting]
    return {
        "noisy_file": noisy_name,
        "clean_file": clean_path.name,
        "image_id": clean_path.stem,
        "noise_setting": setting,
        "description": NOISE_DESCRIPTIONS[setting],
        "seed": seed,
        "components": _fmt_components(components),
        "phases": ";".join(f"{p:.6f}" for p in draw_phases(len(components), seed)),
        "spike_offsets": _fmt_offsets(components),  # one per pair; the mirror is (-row, -col)
        "clipped_pct": round(clipped_pct(clean, components, seed), 2),
        "psnr": round(psnr(clean, noisy), 2),
        "ssim": round(ssim(clean, noisy), 3),
        "pixels_sha256": pixels_sha256(noisy),
    }


def clean_paths(clean_dir, limit=None):
    paths = sorted(Path(clean_dir).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"no .png files in {clean_dir}")
    return paths[:limit] if limit else paths


def generate(clean_dir, out_dir, settings=None, seed=NOISE_SEED, limit=None):
    """Write every noisy image and metadata.csv. Returns the metadata rows."""
    settings = settings or list(NOISE_SETTINGS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for clean_path in clean_paths(clean_dir, limit):
        clean = load_gray(clean_path)
        for setting in settings:
            noisy = make_noisy(clean, setting, seed)
            name = f"{clean_path.stem}_{setting}.png"
            Image.fromarray(noisy).save(out_dir / name, optimize=True)
            rows.append(metadata_row(clean_path, name, clean, noisy, setting, seed))
    with (out_dir / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def check(clean_dir, out_dir):
    """Regenerate every image listed in metadata.csv and compare with the stored file.

    Returns a list of problems (empty means every file matched exactly).
    """
    out_dir = Path(out_dir)
    problems = []
    with (out_dir / "metadata.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        clean = load_gray(Path(clean_dir) / row["clean_file"])
        expected = make_noisy(clean, row["noise_setting"], int(row["seed"]))
        path = out_dir / row["noisy_file"]
        if not path.exists():
            problems.append(f"{row['noisy_file']}: missing")
            continue
        stored = load_gray(path)
        if stored.shape != expected.shape or not np.array_equal(stored, expected):
            problems.append(f"{row['noisy_file']}: pixels differ from a fresh regeneration")
        elif pixels_sha256(expected) != row["pixels_sha256"]:
            problems.append(f"{row['noisy_file']}: sha256 differs from metadata.csv")
    if not rows:
        problems.append("metadata.csv has no rows")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clean", default="data/clean", help="folder of clean PNGs")
    parser.add_argument("--out", default="data/noisy", help="output folder")
    parser.add_argument("--settings", nargs="+", choices=list(NOISE_SETTINGS))
    parser.add_argument("--seed", type=int, default=NOISE_SEED)
    parser.add_argument("--limit", type=int, help="only the first N clean images")
    parser.add_argument("--check", action="store_true",
                        help="verify the stored files instead of writing them")
    args = parser.parse_args(argv)

    if args.check:
        problems = check(args.clean, args.out)
        for p in problems:
            print("FAIL", p)
        print("reproducible: all files match" if not problems else f"{len(problems)} problem(s)")
        return 1 if problems else 0

    rows = generate(args.clean, args.out, args.settings, args.seed, args.limit)
    print(f"wrote {len(rows)} noisy images and metadata.csv to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
