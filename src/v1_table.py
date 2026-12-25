"""Sprint 3 results table: every v1 method on a 20-image subset. Owner: Role 8 (issue [S3] R8).

Methods (docs/experiments.md, section 4): three notch filters x two ways of finding the
spikes, plus the "noisy" do-nothing baseline:

    filters    ideal, butterworth, gaussian
    detection  manual   - the true spike positions from docs/experiments.md, section 2
               auto_mag - Role 7's find_peaks on the LINEAR magnitude |F|
               auto_log - find_peaks on log(1+|F|), as shipped in auto_notch (known bug #158)

auto_mag is a workaround for bugs #158/#159: on the log spectrum the detector returns hundreds
of false peaks. auto_log is run for the ideal filter only, to show the effect in the table.

Run from the repo root:

    python -m src.v1_table

Writes results/v1_table.csv (one row per image, noise setting and method, the shared columns
from docs/experiments.md), results/v1_summary.csv and results/v1_summary.md (means), and
report/figures/v1_examples.png (side-by-side example).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.batch_eval import (
    CSV_COLUMNS, NOISE_SEED, NOISE_SETTINGS, _make_noisy, run_batch, spike_centers, write_csv,
)
from src.compare_manual_auto import detect_centers, load_clean_images
from src.filters import butterworth_notch_mask, gaussian_notch_mask, ideal_notch_mask
from src.fourier import apply_mask, ifft2c
from src.metrics import psnr, ssim

# Filter settings. Butterworth and Gaussian come from results/bw_gauss_tuning.md (Role 6).
# The ideal radius is a placeholder: Role 5's tuning (issue #144) has not landed yet.
IDEAL_RADIUS = 3
BUTTERWORTH_RADIUS, BUTTERWORTH_ORDER = 5, 2
GAUSSIAN_SIGMA = 2

N_IMAGES = 20  # the first 20 files of data/clean/, i.e. clean_001 ... clean_020

FILTERS = {
    "ideal": (f"r={IDEAL_RADIUS}",
              lambda shape, centers: ideal_notch_mask(shape, centers, IDEAL_RADIUS)),
    "butterworth": (f"r={BUTTERWORTH_RADIUS};n={BUTTERWORTH_ORDER}",
                    lambda shape, centers: butterworth_notch_mask(
                        shape, centers, BUTTERWORTH_RADIUS, BUTTERWORTH_ORDER)),
    "gaussian": (f"sigma={GAUSSIAN_SIGMA}",
                 lambda shape, centers: gaussian_notch_mask(shape, centers, GAUSSIAN_SIGMA)),
}


def make_method(filter_name, detection):
    """Build a method dict (the format run_batch expects) for a filter and a detection type.

    Args:
        filter_name: "ideal", "butterworth" or "gaussian".
        detection: "manual", "auto_mag" or "auto_log".

    The timed run() covers the whole method: FFT, detection (auto only), mask, inverse FFT.
    """
    if filter_name not in FILTERS:
        raise ValueError(f"filter_name must be one of {sorted(FILTERS)}, got {filter_name!r}")
    if detection not in ("manual", "auto_mag", "auto_log"):
        raise ValueError(f"unknown detection {detection!r}")
    params, mask_fn = FILTERS[filter_name]

    def run(noisy, components):
        if detection == "manual":
            return apply_mask(noisy, mask_fn(noisy.shape, spike_centers(noisy.shape, components)))
        centers, F = detect_centers(noisy, detection.split("_")[1])
        return ifft2c(F * mask_fn(noisy.shape, centers))

    return {"name": filter_name, "detection": detection, "params": params, "run": run}


def v1_methods():
    """The v1 methods in table order: 3 filters x manual / auto_mag, plus ideal auto_log."""
    pairs = [(f, d) for d in ("manual", "auto_mag") for f in FILTERS] + [("ideal", "auto_log")]
    return [make_method(f, d) for f, d in pairs]


def load_subset(n=N_IMAGES, folder="data/clean"):
    """The first n clean images (sorted by file name) as {image_id: uint8 array}."""
    images = load_clean_images(folder)
    if len(images) < n:
        raise ValueError(f"Need {n} images in {folder}, found {len(images)}")
    return dict(list(images.items())[:n])


def summarise(rows):
    """Mean PSNR, SSIM and time per (noise setting, method, detection).

    Adds n (images), gain_db (mean PSNR gain over the noisy baseline) and worse (number of
    images where the method scored below the noisy image).
    """
    df = pd.DataFrame(rows)
    base = df[df["method"] == "noisy"].set_index(["image_id", "noise_setting"])["psnr"]
    df["gain"] = df["psnr"] - df.set_index(["image_id", "noise_setting"]).index.map(base).values
    df["is_worse"] = df["gain"] < 0
    out = (df.groupby(["noise_setting", "method", "detection", "params"], sort=False)
             .agg(n=("psnr", "size"), psnr=("psnr", "mean"), ssim=("ssim", "mean"),
                  time_s=("time_s", "mean"), gain_db=("gain", "mean"), worse=("is_worse", "sum"))
             .reset_index())
    # "noisy" first, then by noise setting
    out["_order"] = (out["method"] != "noisy").astype(int)
    out = out.sort_values(["noise_setting", "_order"], kind="stable").drop(columns="_order")
    return out.round({"psnr": 2, "ssim": 3, "time_s": 4, "gain_db": 2}).reset_index(drop=True)


def to_markdown(summary):
    """Render the summary as one Markdown table per noise setting."""
    lines = []
    for setting, part in summary.groupby("noise_setting", sort=False):
        lines += [f"### {setting}", "",
                  "| Method | Detection | Params | PSNR (dB) | SSIM | Time (s) | Gain (dB) | Worse than noisy |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in part.itertuples():
            lines.append(f"| {r.method} | {r.detection} | {r.params or '-'} | {r.psnr:.2f} | "
                         f"{r.ssim:.3f} | {r.time_s:.4f} | {r.gain_db:+.2f} | {r.worse}/{r.n} |")
        lines.append("")
    return "\n".join(lines)


def make_figure(images, image_id, path):
    """Side-by-side example: clean, noisy and each manual-centre method, for N1 and N2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clean = images[image_id].astype(np.float64)
    methods = [m for m in v1_methods() if m["detection"] == "manual"]
    fig, axes = plt.subplots(len(NOISE_SETTINGS), 2 + len(methods),
                             figsize=(3 * (2 + len(methods)), 3.7 * len(NOISE_SETTINGS)))
    for row, (setting, components) in enumerate(NOISE_SETTINGS.items()):
        noisy = _make_noisy(clean, components, NOISE_SEED)
        panels = [("clean", clean), (f"{setting} noisy\n{psnr(clean, noisy):.1f} dB", noisy)]
        for m in methods:
            out = np.clip(m["run"](noisy, components), 0, 255)
            panels.append((f"{m['name']} ({m['params']})\n{psnr(clean, out):.1f} dB / "
                           f"SSIM {ssim(clean, out):.3f}", out))
        for ax, (title, img) in zip(axes[row], panels):
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"{image_id}: manual notch centres", fontsize=11)
    fig.tight_layout(h_pad=2.5)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Sprint 3: evaluate every v1 method.")
    parser.add_argument("--n", type=int, default=N_IMAGES, help="number of clean images")
    parser.add_argument("--repeats", type=int, default=3, help="timing repeats (median)")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--figure", default="report/figures/v1_examples.png")
    parser.add_argument("--figure-image", default="clean_001")
    args = parser.parse_args()

    images = load_subset(args.n)
    rows = run_batch(images, NOISE_SETTINGS, v1_methods(), repeats=args.repeats)
    out = Path(args.out_dir)
    write_csv(rows, out / "v1_table.csv")
    summary = summarise(rows)
    summary.to_csv(out / "v1_summary.csv", index=False)
    (out / "v1_summary.md").write_text(to_markdown(summary), encoding="utf-8")
    if args.figure and args.figure_image in images:
        make_figure(images, args.figure_image, args.figure)

    print(f"{len(images)} images x {len(NOISE_SETTINGS)} settings -> {len(rows)} rows "
          f"({', '.join(CSV_COLUMNS[:3])}, ...)")
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
