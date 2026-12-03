"""Batch evaluation loop. Owner: Role 8 (issue [S2] R8).

Scores one or more restoration methods over a set of clean images and noise settings,
and writes one CSV row per (image, noise setting, method) in the shared format from
docs/experiments.md, section 5:

    image_id, noise_setting, method, detection, psnr, ssim, time_s, params

Run from the repo root to regenerate results/first_batch.csv:

    python -m src.batch_eval

Sprint 2 runs ONE method (ideal notch, manual centres) on the 5 development images
T1-T5 under noise settings N1 and N2, plus the "noisy" do-nothing baseline.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from skimage import data, transform

from src.filters import ideal_notch_mask
from src.metrics import psnr, ssim, timed

CSV_COLUMNS = ["image_id", "noise_setting", "method", "detection",
               "psnr", "ssim", "time_s", "params"]

# ----- Test images (docs/experiments.md, section 1) -----

TEST_IMAGES = {"T1": "camera", "T2": "page", "T3": "moon", "T4": "brick", "T5": "grass"}


def load_test_image(name):
    """Return one of the 5 development images as a 512x512 uint8 grayscale array.

    Copied from docs/experiments.md so every member uses the same pixels.
    """
    if name == "page":
        p = data.page().astype(float) / 255
        scale = 512 / p.shape[0]
        big = transform.resize(p, (512, round(p.shape[1] * scale)), anti_aliasing=True)
        left = (big.shape[1] - 512) // 2
        return np.clip(np.round(big[:, left:left + 512] * 255), 0, 255).astype(np.uint8)
    return getattr(data, name)()


# ----- Noise settings (docs/experiments.md, section 2) -----
# Each component is (u, v, A): u, v in whole cycles per image, A in grey levels.

NOISE_SETTINGS = {
    "N1": [(40, 0, 20)],
    "N2": [(48, 48, 25), (0, 64, 25)],
}
NOISE_SEED = 407


def spike_centers(shape, components):
    """True spike positions (row, col) in the centred spectrum, one per component.

    The symmetric partner is not listed; the notch mask functions add it themselves.
    """
    rows, cols = shape[:2]
    return [(rows // 2 + v, cols // 2 + u) for u, v, _ in components]


# TODO: replace with src.noise (Role 3) once it is merged.
def _make_noisy(clean, components, seed=NOISE_SEED):
    """Add the sine components to clean, then clip, round and store as uint8.

    Phases come from one numpy generator seeded with `seed`, drawn in component order.
    """
    rows, cols = clean.shape
    y, x = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(seed)
    noisy = clean.astype(np.float64)
    for u, v, amplitude in components:
        phase = rng.uniform(0, 2 * np.pi)
        noisy = noisy + amplitude * np.sin(2 * np.pi * (u * x / cols + v * y / rows) + phase)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


# TODO: replace with src.fourier.fft2c / ifft2c (Role 4) once they are merged.
def _apply_mask(img, mask):
    """Multiply the centred spectrum of img by mask and return the real inverse FFT."""
    F = np.fft.fftshift(np.fft.fft2(img.astype(np.float64)))
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * mask)))


# ----- Methods -----
# A method is a dict with a name, the detection type, a params string for the CSV, and
# run(noisy, components) -> restored image. Timing covers the whole run() call.

def ideal_manual(radius):
    """Ideal notch filter at the known (manual) spike positions."""
    def run(noisy, components):
        mask = ideal_notch_mask(noisy.shape, spike_centers(noisy.shape, components), radius)
        return _apply_mask(noisy, mask)
    return {"name": "ideal", "detection": "manual", "params": f"r={radius}", "run": run}


# ----- Batch loop -----

def run_batch(images, noise_settings, methods, repeats=3, seed=NOISE_SEED):
    """Score every method on every (image, noise setting) pair.

    Args:
        images: dict image_id -> clean image (2D, 0..255).
        noise_settings: dict setting name -> list of (u, v, A) components.
        methods: list of method dicts (see ideal_manual).
        repeats: timing repeats per method; the median time is reported.
        seed: noise seed, shared by every image so runs are reproducible.

    Returns:
        A list of row dicts with the keys in CSV_COLUMNS. The first row for each
        pair is the "noisy" baseline (no filtering, time 0).
    """
    rows = []
    for image_id, clean in images.items():
        clean = np.asarray(clean, dtype=np.float64)
        for setting, components in noise_settings.items():
            noisy = _make_noisy(clean, components, seed)
            rows.append(_row(image_id, setting, "noisy", "none", clean, noisy, 0.0, ""))
            for method in methods:
                restored, seconds = timed(method["run"], noisy, components, repeats=repeats)
                rows.append(_row(image_id, setting, method["name"], method["detection"],
                                 clean, restored, seconds, method["params"]))
    return rows


def _row(image_id, setting, method, detection, clean, test, seconds, params):
    return {
        "image_id": image_id,
        "noise_setting": setting,
        "method": method,
        "detection": detection,
        "psnr": round(psnr(clean, test), 2),
        "ssim": round(ssim(clean, test), 3),
        "time_s": round(seconds, 4),
        "params": params,
    }


def write_csv(rows, path):
    """Write rows to path with the shared column order, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Run the Sprint 2 batch evaluation.")
    parser.add_argument("--out", default="results/first_batch.csv")
    parser.add_argument("--radius", type=int, default=3, help="ideal notch radius in pixels")
    parser.add_argument("--repeats", type=int, default=3, help="timing repeats (median reported)")
    args = parser.parse_args()

    images = {tid: load_test_image(name) for tid, name in TEST_IMAGES.items()}
    rows = run_batch(images, NOISE_SETTINGS, [ideal_manual(args.radius)], repeats=args.repeats)
    write_csv(rows, args.out)

    print(f"Wrote {len(rows)} rows to {args.out}")
    for r in rows:
        print(f"{r['image_id']} {r['noise_setting']} {r['method']:<6} "
              f"PSNR {r['psnr']:6.2f}  SSIM {r['ssim']:.3f}  {r['time_s']:.4f}s")


if __name__ == "__main__":
    main()
