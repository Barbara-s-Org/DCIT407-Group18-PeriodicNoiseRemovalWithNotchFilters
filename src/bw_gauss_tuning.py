"""Sprint 2 Role 6: end-to-end Butterworth and Gaussian notch tuning.

Run from the repository root with ``python -m src.bw_gauss_tuning``.
The experiment uses the shared T1--T5 images, N1/N2 noise settings, seed,
manual ground-truth spike locations, and metric conventions in
``docs/experiments.md``. The output contains every tested configuration so
that the selected parameters can be independently checked.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from skimage import data, transform

from src.batch_eval import NOISE_SEED, NOISE_SETTINGS, TEST_IMAGES, _make_noisy, spike_centers
from src.filters import butterworth_notch_mask, gaussian_notch_mask
from src.metrics import psnr, ssim, timed

CSV_COLUMNS = ["image_id", "noise_setting", "method", "detection", "psnr", "ssim", "time_s", "params"]
DEFAULT_BUTTERWORTH_ORDERS = (1, 2, 3, 4)
DEFAULT_GAUSSIAN_SIGMAS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
DEFAULT_RADIUS = 5.0


def load_development_images():
    """Load the five shared 512x512 grayscale development images (T1--T5)."""
    images = {}
    for image_id, name in TEST_IMAGES.items():
        if name == "page":
            page = data.page().astype(float) / 255.0
            scale = 512 / page.shape[0]
            resized = transform.resize(page, (512, round(page.shape[1] * scale)), anti_aliasing=True)
            left = (resized.shape[1] - 512) // 2
            image = np.clip(np.round(resized[:, left:left + 512] * 255), 0, 255).astype(np.uint8)
        else:
            image = getattr(data, name)()
        if image.shape != (512, 512):
            raise ValueError(f"{image_id} ({name}) must be 512x512; got {image.shape}")
        images[image_id] = image
    return images


def apply_notch_filter(image, mask):
    """Apply a centred frequency mask and return a clipped float restoration."""
    spectrum = np.fft.fftshift(np.fft.fft2(np.asarray(image, dtype=np.float64)))
    restored = np.fft.ifft2(np.fft.ifftshift(spectrum * mask)).real
    return np.clip(restored, 0.0, 255.0)


def butterworth_manual(radius=DEFAULT_RADIUS, order=2):
    """Build a manual-centre Butterworth restoration method."""
    def run(noisy, components):
        centers = spike_centers(noisy.shape, components)
        mask = butterworth_notch_mask(noisy.shape, centers, radius=radius, order=order)
        return apply_notch_filter(noisy, mask)
    return {"name": "butterworth", "detection": "manual", "params": f"r={radius:g};n={order}", "run": run}


def gaussian_manual(sigma=4.0):
    """Build a manual-centre Gaussian restoration method."""
    def run(noisy, components):
        centers = spike_centers(noisy.shape, components)
        mask = gaussian_notch_mask(noisy.shape, centers, sigma=sigma)
        return apply_notch_filter(noisy, mask)
    return {"name": "gaussian", "detection": "manual", "params": f"sigma={sigma:g}", "run": run}


def tune_filters(images=None, butterworth_orders=DEFAULT_BUTTERWORTH_ORDERS,
                 gaussian_sigmas=DEFAULT_GAUSSIAN_SIGMAS, radius=DEFAULT_RADIUS,
                 repeats=3, seed=NOISE_SEED):
    """Evaluate all candidates on T1--T5 under N1/N2 and return rows and winners.

    Candidate selection maximizes mean PSNR across all ten image/noise pairs.
    SSIM and median runtime are also retained in the output for comparison.
    """
    images = load_development_images() if images is None else images
    methods = [butterworth_manual(radius, order) for order in butterworth_orders]
    methods += [gaussian_manual(sigma) for sigma in gaussian_sigmas]
    rows = []

    for image_id, clean in images.items():
        clean = np.asarray(clean, dtype=np.float64)
        if clean.ndim != 2:
            raise ValueError(f"{image_id} must be a 2D grayscale image")
        for setting, components in NOISE_SETTINGS.items():
            noisy = _make_noisy(clean, components, seed)
            rows.append(_score_row(image_id, setting, "noisy", "none", clean, noisy, 0.0, ""))
            for method in methods:
                restored, elapsed = timed(method["run"], noisy, components, repeats=repeats)
                rows.append(_score_row(image_id, setting, method["name"], method["detection"],
                                       clean, restored, elapsed, method["params"]))

    winners = {}
    for method_name in ("butterworth", "gaussian"):
        candidates = [row for row in rows if row["method"] == method_name]
        by_params = {}
        for row in candidates:
            by_params.setdefault(row["params"], []).append(row["psnr"])
        winners[method_name] = max(
            ((float(np.mean(scores)), params) for params, scores in by_params.items()),
            key=lambda item: item[0],
        )
    return rows, winners


def _score_row(image_id, setting, method, detection, clean, restored, seconds, params):
    return {
        "image_id": image_id,
        "noise_setting": setting,
        "method": method,
        "detection": detection,
        "psnr": round(psnr(clean, restored), 2),
        "ssim": round(ssim(clean, restored), 3),
        "time_s": round(seconds, 4),
        "params": params,
    }


def write_results(rows, output_path):
    """Write the complete tuning sweep using the shared project CSV schema."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Tune Butterworth and Gaussian notch filters on T1--T5.")
    parser.add_argument("--out", default="results/bw_gauss_tuning.csv")
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS,
                        help="fixed Butterworth notch radius while tuning order")
    parser.add_argument("--repeats", type=int, default=3, help="timing repeats; median is recorded")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    rows, winners = tune_filters(radius=args.radius, repeats=args.repeats)
    write_results(rows, args.out)
    print(f"Wrote {len(rows)} rows to {args.out}")
    for method, (mean_psnr, params) in winners.items():
        print(f"Best {method}: {params} (mean PSNR {mean_psnr:.2f} dB across 10 image/noise pairs)")


if __name__ == "__main__":
    main()
