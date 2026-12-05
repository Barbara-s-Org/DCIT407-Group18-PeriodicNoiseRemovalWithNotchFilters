"""Manual vs automatic notch comparison. Owner: Role 9 (issue #148, [S2] R9).

Compares the ideal notch filter with MANUAL centres (the true spike positions from
docs/experiments.md, section 2) against the same filter with AUTOMATIC centres found by
Role 7's detector (src.detect.find_peaks), under noise settings N1 and N2, on:

    dev    - the 5 development images T1-T5 (docs/experiments.md, section 1)
    clean  - the real photos in data/clean/ from Role 2 (data/SOURCES.md)

Two automatic variants are run, because the detector's input is not fixed yet
(src/fourier.py has no spectrum function and docs/interfaces.md is not in the repo):

    auto_log  - find_peaks on log(1 + |F|), as its docstring suggests ("typically log-scaled")
    auto_mag  - find_peaks on |F|, the linear magnitude spectrum

Both use find_peaks' default parameters (dc_radius=10, min_distance=10, threshold_rel=0.6)
and the same notch radius as the manual method, so the only difference is where the
notches go.

Run from the repo root (both image sets by default):

    python -m src.compare_manual_auto
    python -m src.compare_manual_auto --images dev      # T1-T5 only
    python -m src.compare_manual_auto --images clean    # data/clean/ only

Outputs:
    results/week6_comparison.csv  - shared results format (docs/experiments.md, section 5)
    results/week6_detection.csv   - detection accuracy per image and noise setting
    report/figures/week6_*.png    - figures used in results/week6_comparison.md
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from skimage import io

from src.batch_eval import (
    NOISE_SEED, NOISE_SETTINGS, TEST_IMAGES, _make_noisy, ideal_manual,
    load_test_image, run_batch, spike_centers, write_csv,
)
from src.detect import find_peaks
from src.filters import ideal_notch_mask

DETECTION_COLUMNS = ["image_id", "noise_setting", "detection", "true_spikes",
                     "found", "missed", "false_peaks", "clipped_pct", "false_peak_positions"]

# find_peaks defaults, repeated here so they are written into the CSV params column.
DETECT_DEFAULTS = {"dc_radius": 10, "min_distance": 10, "threshold_rel": 0.6}

CLEAN_DIR = "data/clean"

SPECTRA = {
    "log": lambda F: np.log1p(np.abs(F)),
    "mag": np.abs,
}


# ----- Image sets -----

def load_clean_images(folder=CLEAN_DIR):
    """Load every PNG in folder as a 2D uint8 grayscale image, keyed by file stem.

    Args:
        folder: directory with the clean images (data/clean/ by default).

    Returns:
        dict image_id -> 2D uint8 array, sorted by file name (e.g. "clean_001").

    Raises:
        FileNotFoundError: if the folder has no PNG files.
        ValueError: if an image is not 2D grayscale uint8.
    """
    paths = sorted(Path(folder).glob("*.png"))
    if not paths:
        raise FileNotFoundError(f"No PNG images found in {folder}")
    images = {}
    for path in paths:
        img = io.imread(path)
        if img.ndim != 2 or img.dtype != np.uint8:
            raise ValueError(f"{path} must be 2D grayscale uint8, got shape {img.shape}, "
                             f"dtype {img.dtype}")
        images[path.stem] = img
    return images


def load_image_sets(which="all", clean_dir=CLEAN_DIR):
    """Return the images to test: "dev" (T1-T5), "clean" (data/clean/) or "all" (both)."""
    if which not in ("dev", "clean", "all"):
        raise ValueError(f"which must be 'dev', 'clean' or 'all', got {which!r}")
    images = {}
    if which in ("dev", "all"):
        images.update({tid: load_test_image(name) for tid, name in TEST_IMAGES.items()})
    if which in ("clean", "all"):
        images.update(load_clean_images(clean_dir))
    return images


# ----- Spectrum helpers -----

def centred_spectrum(img):
    """Return the fftshift-centred complex spectrum of a 2D image."""
    return np.fft.fftshift(np.fft.fft2(np.asarray(img, dtype=np.float64)))


def detect_centers(noisy, spectrum="log", **detect_kwargs):
    """Run Role 7's detector on one noisy image.

    Args:
        noisy: 2D image (0..255).
        spectrum: "log" for log(1 + |F|) or "mag" for |F|.
        **detect_kwargs: passed to find_peaks (defaults to DETECT_DEFAULTS).

    Returns:
        (centers, F): list of (row, col) peaks and the centred complex spectrum.
    """
    if spectrum not in SPECTRA:
        raise ValueError(f"spectrum must be one of {sorted(SPECTRA)}, got {spectrum!r}")
    F = centred_spectrum(noisy)
    kwargs = {**DETECT_DEFAULTS, **detect_kwargs}
    peaks = find_peaks(SPECTRA[spectrum](F), **kwargs)
    return [(int(r), int(c)) for r, c in peaks], F


# ----- Methods (same dict format as src.batch_eval.ideal_manual) -----

def ideal_auto(radius, spectrum="log", **detect_kwargs):
    """Ideal notch filter at the centres found by the automatic detector.

    The timed run() covers FFT, detection, mask and inverse FFT
    (docs/experiments.md, section 5). The noise components are ignored.
    """
    kwargs = {**DETECT_DEFAULTS, **detect_kwargs}

    def run(noisy, components):
        centers, F = detect_centers(noisy, spectrum, **kwargs)
        mask = ideal_notch_mask(noisy.shape, centers, radius)
        return np.real(np.fft.ifft2(np.fft.ifftshift(F * mask)))

    params = (f"r={radius};spectrum={spectrum};dc={kwargs['dc_radius']};"
              f"md={kwargs['min_distance']};th={kwargs['threshold_rel']}")
    return {"name": "ideal", "detection": f"auto_{spectrum}", "params": params, "run": run}


# ----- Detection accuracy -----

def _pair_key(point, shape):
    """Identify a spike and its symmetric partner with one key, so pairs count once."""
    rows, cols = shape[:2]
    r, c = int(point[0]), int(point[1])
    partner = (2 * (rows // 2) - r, 2 * (cols // 2) - c)
    return min((r, c), partner)


def score_detection(detected, truth, shape, tolerance=1):
    """Compare detected peaks with the true spikes, counting symmetric pairs once.

    A true spike is found if any detected peak (or its partner) lies within
    `tolerance` pixels of it in both row and column.

    Args:
        detected: iterable of (row, col) peaks from the detector.
        truth: iterable of (row, col) true spike centres (one per component).
        shape: spectrum shape (rows, cols).
        tolerance: allowed position error in pixels.

    Returns:
        dict with true_spikes, found, missed, false_peaks and a sorted list
        false_peak_positions (one entry per false pair).
    """
    det_keys = {_pair_key(p, shape) for p in detected}
    true_keys = {_pair_key(p, shape) for p in truth}

    def near(a, b):
        return abs(a[0] - b[0]) <= tolerance and abs(a[1] - b[1]) <= tolerance

    found = {t for t in true_keys if any(near(t, d) for d in det_keys)}
    false = sorted(d for d in det_keys if not any(near(d, t) for t in true_keys))
    return {
        "true_spikes": len(true_keys),
        "found": len(found),
        "missed": len(true_keys) - len(found),
        "false_peaks": len(false),
        "false_peak_positions": false,
    }


def clipped_percent(clean, components, seed=NOISE_SEED):
    """Percentage of pixels that leave 0..255 when the noise is added (and so get clipped).

    Uses the same sine components and phase draws as src.batch_eval._make_noisy.
    Clipping cannot be undone by any frequency filter (docs/experiments.md, section 2).
    """
    clean = np.asarray(clean, dtype=np.float64)
    rows, cols = clean.shape
    y, x = np.mgrid[0:rows, 0:cols]
    rng = np.random.default_rng(seed)
    noisy = clean.copy()
    for u, v, amplitude in components:
        phase = rng.uniform(0, 2 * np.pi)
        noisy = noisy + amplitude * np.sin(2 * np.pi * (u * x / cols + v * y / rows) + phase)
    return float(100.0 * np.mean((noisy < 0) | (noisy > 255)))


def detection_rows(images, noise_settings, spectra=("log", "mag"), seed=NOISE_SEED,
                   **detect_kwargs):
    """Score the detector on every (image, noise setting, spectrum) combination."""
    rows = []
    for image_id, clean in images.items():
        clean = np.asarray(clean, dtype=np.float64)
        for setting, components in noise_settings.items():
            noisy = _make_noisy(clean, components, seed)
            truth = spike_centers(noisy.shape, components)
            clipped = round(clipped_percent(clean, components, seed), 1)
            for spectrum in spectra:
                centers, _ = detect_centers(noisy, spectrum, **detect_kwargs)
                score = score_detection(centers, truth, noisy.shape)
                positions = score.pop("false_peak_positions")
                # Keep the CSV readable: list at most 10 false pairs.
                shown = ";".join(f"{r}/{c}" for r, c in positions[:10])
                if len(positions) > 10:
                    shown += f";...(+{len(positions) - 10})"
                rows.append({"image_id": image_id, "noise_setting": setting,
                             "detection": f"auto_{spectrum}", **score,
                             "clipped_pct": clipped, "false_peak_positions": shown})
    return rows


def write_detection_csv(rows, path):
    """Write detection rows with DETECTION_COLUMNS, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DETECTION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# ----- Figures -----

# Chart colours: categorical slots 1 and 2 of the reference palette (dataviz skill),
# validated for colour-blind separation; the noisy baseline is a neutral grey.
_COLOR_MANUAL = "#257de0"
_COLOR_AUTO_LOG = "#f47230"
_COLOR_BASELINE = "#9c9c9c"
_COLOR_TEXT = "#191919"
_COLOR_TEXT_2 = "#666666"


def make_figures(images, rows, radius, out_dir):
    """Save every figure referenced in results/week6_comparison.md that the images allow.

    week6_spectra.png and week6_T2_N1.png need T1 and T2 (the dev set);
    week6_clean_psnr.png needs at least one image from data/clean/.

    Args:
        images: dict image_id -> clean image, as passed to run_batch.
        rows: the result rows returned by run_batch for those images.
        radius: notch radius used for the methods.
        out_dir: folder for the PNG files.

    Returns:
        List of the paths written.
    """
    import matplotlib
    matplotlib.use("Agg")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if "T1" in images and "T2" in images:
        written += _make_dev_figures(images, radius, out_dir)
    clean_rows = [r for r in rows if r["image_id"] not in TEST_IMAGES]
    if clean_rows:
        written.append(_make_clean_chart(clean_rows, out_dir))
    return written


def _make_clean_chart(rows, out_dir):
    """Dot chart of PSNR per real image: noisy, manual (= auto_mag) and auto_log, N1 and N2."""
    import matplotlib.pyplot as plt

    ids = sorted({r["image_id"] for r in rows})
    labels = [i.replace("clean_", "") for i in ids]
    lookup = {(r["image_id"], r["noise_setting"], r["detection"]): r["psnr"] for r in rows}
    settings = [s for s in NOISE_SETTINGS if any(r["noise_setting"] == s for r in rows)]

    fig, axes = plt.subplots(1, len(settings), figsize=(6.2 * len(settings), 5.4),
                             sharey=True, squeeze=False)
    x = np.arange(len(ids))
    series = [("none", "noisy (no filter)", _COLOR_BASELINE, "_", 90),
              ("manual", "manual (auto_mag identical)", _COLOR_MANUAL, "o", 34),
              ("auto_log", "auto_log", _COLOR_AUTO_LOG, "D", 30)]
    for ax, setting in zip(axes[0], settings):
        for detection, label, color, marker, size in series:
            y = [lookup.get((i, setting, detection), np.nan) for i in ids]
            ax.scatter(x, y, s=size, marker=marker, color=color, label=label, zorder=3,
                       edgecolors="white" if marker != "_" else None, linewidths=1.0)
        ax.set_title(f"{setting}", color=_COLOR_TEXT, fontsize=11, loc="left")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, color=_COLOR_TEXT_2)
        ax.set_xlabel("data/clean image", color=_COLOR_TEXT_2, fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8, zorder=0)
        ax.tick_params(colors=_COLOR_TEXT_2, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
    axes[0][0].set_ylabel("PSNR (dB), higher is better", color=_COLOR_TEXT_2, fontsize=9)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Real images (data/clean): manual vs automatic notch centres",
                 x=0.01, ha="left", color=_COLOR_TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out_dir / "week6_clean_psnr.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def _make_dev_figures(images, radius, out_dir):
    """Figures 1 and 2 of the report: T1/N1 spectra and the T2/N1 page failure."""
    import matplotlib.pyplot as plt

    components = NOISE_SETTINGS["N1"]

    # Figure 1: where the detector puts notches on T1 / N1.
    noisy = _make_noisy(np.asarray(images["T1"], dtype=np.float64), components)
    truth = spike_centers(noisy.shape, components)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    for ax, spectrum in zip(axes, ("log", "mag")):
        centers, F = detect_centers(noisy, spectrum)
        ax.imshow(np.log1p(np.abs(F)), cmap="gray")
        if centers:
            pts = np.array(centers)
            ax.scatter(pts[:, 1], pts[:, 0], s=14, facecolors="none", edgecolors="red",
                       linewidths=0.8, label=f"detected ({len(centers)})")
        tp = np.array(truth + [(2 * 256 - r, 2 * 256 - c) for r, c in truth])
        ax.scatter(tp[:, 1], tp[:, 0], s=90, marker="+", color="lime", linewidths=1.5,
                   label="true spikes")
        ax.set_title(f"find_peaks on {'log(1+|F|)' if spectrum == 'log' else '|F|'}")
        ax.legend(loc="lower left", fontsize=8)
        ax.axis("off")
    fig.suptitle("T1 camera, N1: peaks found with default settings (threshold_rel=0.6)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "week6_spectra.png", dpi=110)
    plt.close(fig)

    # Figure 2: T2 page under N1, clean / noisy / manual / auto_mag.
    clean = np.asarray(images["T2"], dtype=np.float64)
    noisy = _make_noisy(clean, components)
    manual = ideal_manual(radius)["run"](noisy, components)
    auto = ideal_auto(radius, "mag")["run"](noisy, components)
    from src.metrics import psnr
    panels = [("clean", clean), (f"noisy ({psnr(clean, noisy):.1f} dB)", noisy),
              (f"manual ({psnr(clean, manual):.1f} dB)", manual),
              (f"auto_mag ({psnr(clean, auto):.1f} dB)", auto)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 255)[96:352, 96:352], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle("T2 page, N1 (centre crop): automatic detection also notches the text-line "
                 "frequency")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_dir / "week6_T2_N1.png", dpi=110)
    plt.close(fig)
    return [out_dir / "week6_spectra.png", out_dir / "week6_T2_N1.png"]


# ----- Main -----

def main():
    parser = argparse.ArgumentParser(description="Compare manual vs automatic notch centres.")
    parser.add_argument("--out", default="results/week6_comparison.csv")
    parser.add_argument("--detection-out", default="results/week6_detection.csv")
    parser.add_argument("--fig-dir", default="report/figures")
    parser.add_argument("--radius", type=int, default=3, help="ideal notch radius in pixels")
    parser.add_argument("--repeats", type=int, default=3, help="timing repeats (median reported)")
    parser.add_argument("--no-figures", action="store_true", help="skip the PNG figures")
    parser.add_argument("--images", choices=("dev", "clean", "all"), default="all",
                        help="dev = T1-T5, clean = data/clean/, all = both (default)")
    parser.add_argument("--clean-dir", default=CLEAN_DIR, help="folder of real clean images")
    args = parser.parse_args()

    images = load_image_sets(args.images, args.clean_dir)
    methods = [ideal_manual(args.radius), ideal_auto(args.radius, "log"),
               ideal_auto(args.radius, "mag")]
    rows = run_batch(images, NOISE_SETTINGS, methods, repeats=args.repeats)
    write_csv(rows, args.out)

    det = detection_rows(images, NOISE_SETTINGS)
    write_detection_csv(det, args.detection_out)

    if not args.no_figures:
        for path in make_figures(images, rows, args.radius, args.fig_dir):
            print(f"Saved {path}")

    print(f"Wrote {len(rows)} rows to {args.out} and {len(det)} rows to {args.detection_out}")
    for r in rows:
        print(f"{r['image_id']} {r['noise_setting']} {r['detection']:<8} "
              f"PSNR {r['psnr']:6.2f}  SSIM {r['ssim']:.3f}  {r['time_s']:.4f}s")
    for d in det:
        print(f"{d['image_id']} {d['noise_setting']} {d['detection']:<8} "
              f"found {d['found']}/{d['true_spikes']}  false pairs {d['false_peaks']}")


if __name__ == "__main__":
    main()
