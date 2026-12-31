"""Sprint 3 manual vs automatic comparison of the v1 pipeline. Owner: Role 9 ([S3] R9).

Compares the notch methods exactly as they are on main, under noise settings N1 and N2:

    manual        - ideal notch at the true spike centres (docs/experiments.md, section 2)
    auto_notch    - Role 7's src.detect.auto_notch(img) with its default settings
                    (log spectrum, dc_radius=10, min_distance=10, threshold_rel=0.6)
    auto_mag      - the same detector and notch, but given the linear magnitude |F|,
                    which is the fix proposed for bug B1 in results/v1_comparison.md

All three use the same ideal notch radius as auto_notch (notch_radius=5 by default),
so the only difference between them is where the notches are placed.

Images: the dev set T1-T5 and every PNG in data/clean/ (50 images in Sprint 3).

Run from the repo root:

    python -m src.compare_v1
    python -m src.compare_v1 --images dev --repeats 1    # quick check on T1-T5

Outputs:
    results/v1_comparison.csv   - shared results format (docs/experiments.md, section 5)
    results/v1_detection.csv    - detection accuracy per image and noise setting
    report/figures/v1_*.png     - figures used in results/v1_comparison.md
"""

import argparse
import inspect

import numpy as np

from src.batch_eval import (
    NOISE_SETTINGS, TEST_IMAGES, _make_noisy, ideal_manual, run_batch, write_csv,
)
from src.compare_manual_auto import (
    CLEAN_DIR, detection_rows, ideal_auto, load_image_sets, write_detection_csv,
)
from src.detect import auto_notch

# auto_notch's own defaults, read from its signature so this script follows any change.
AUTO_NOTCH_DEFAULTS = {
    name: p.default for name, p in inspect.signature(auto_notch).parameters.items()
    if p.default is not inspect.Parameter.empty
}
NOTCH_RADIUS = AUTO_NOTCH_DEFAULTS["notch_radius"]


# ----- Methods (same dict format as src.batch_eval.ideal_manual) -----

def auto_notch_v1(**kwargs):
    """Role 7's auto_notch as a batch method. The noise components are ignored.

    Args:
        **kwargs: optional overrides of auto_notch's parameters.
    """
    settings = {**AUTO_NOTCH_DEFAULTS, **kwargs}

    def run(noisy, components):
        return auto_notch(np.asarray(noisy, dtype=np.float64), **settings)

    params = (f"r={settings['notch_radius']};spectrum=log;dc={settings['dc_radius']};"
              f"md={settings['min_distance']};th={settings['threshold_rel']}")
    return {"name": "ideal", "detection": "auto_notch", "params": params, "run": run}


def v1_methods(radius=NOTCH_RADIUS):
    """The three methods compared in results/v1_comparison.md, all at the same radius."""
    return [ideal_manual(radius), auto_notch_v1(notch_radius=radius), ideal_auto(radius, "mag")]


# ----- Figures -----

_COLOR_AUTO_MAG = "#257de0"
_COLOR_AUTO_NOTCH = "#f47230"
_COLOR_TEXT = "#191919"
_COLOR_TEXT_2 = "#666666"
_COLOR_GRID = "#e6e6e6"


def make_scatter(rows, out_path, radius=NOTCH_RADIUS):
    """Manual PSNR (x) vs automatic PSNR (y) for every image and noise setting.

    Points on the diagonal match manual; points below it are worse than manual.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    psnr = {(r["image_id"], r["noise_setting"], r["detection"]): r["psnr"] for r in rows}
    cases = sorted({(r["image_id"], r["noise_setting"]) for r in rows})
    manual = np.array([psnr[c + ("manual",)] for c in cases])
    noisy = np.array([psnr[c + ("none",)] for c in cases])

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    lo = float(min(noisy.min(), 15.0))
    hi = float(max(manual.max(), 55.0))
    ax.plot([lo, hi], [lo, hi], color="#bbbbbb", linewidth=1, zorder=1)
    ax.text(hi - 0.5, hi - 1.2, "same as manual", ha="right", va="top", fontsize=8,
            color=_COLOR_TEXT_2, rotation=45, rotation_mode="anchor")
    series = [("auto_mag", "auto_mag (proposed fix)", _COLOR_AUTO_MAG, "o", 30),
              ("auto_notch", "auto_notch v1 (as on main)", _COLOR_AUTO_NOTCH, "D", 26)]
    for detection, label, color, marker, size in series:
        y = np.array([psnr[c + (detection,)] for c in cases])
        ax.scatter(manual, y, s=size, marker=marker, color=color, edgecolors="white",
                   linewidths=0.8, label=label, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Manual PSNR (dB)", color=_COLOR_TEXT_2, fontsize=9)
    ax.set_ylabel("Automatic PSNR (dB)", color=_COLOR_TEXT_2, fontsize=9)
    ax.grid(color=_COLOR_GRID, linewidth=0.8, zorder=0)
    ax.tick_params(colors=_COLOR_TEXT_2, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title(f"Automatic vs manual, {len(cases)} image/noise cases (ideal notch, "
                 f"r={radius:g})", loc="left", fontsize=10.5, color=_COLOR_TEXT)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path


def make_example(images, image_id, setting, radius, out_path, noise_settings=None):
    """Clean / noisy / manual / auto_notch / auto_mag panels for one image (centre half).

    Args:
        images: dict image_id -> clean image.
        image_id, setting: which image and noise setting to show.
        radius: ideal notch radius for every method.
        out_path: PNG file to write.
        noise_settings: dict of noise settings (default: NOISE_SETTINGS from batch_eval).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.metrics import psnr

    clean = np.asarray(images[image_id], dtype=np.float64)
    components = (NOISE_SETTINGS if noise_settings is None else noise_settings)[setting]
    noisy = _make_noisy(clean, components)
    outputs = [(m["detection"], m["run"](noisy, components)) for m in v1_methods(radius)]
    panels = [("clean", clean), (f"noisy ({psnr(clean, noisy):.1f} dB)", noisy)]
    panels += [(f"{name} ({psnr(clean, img):.1f} dB)", img) for name, img in outputs]

    rows, cols = clean.shape
    crop = (slice(rows // 4, 3 * rows // 4), slice(cols // 4, 3 * cols // 4))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.1))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 255)[crop], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{image_id}, {setting} (centre crop, ideal notch r={radius:g})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    return out_path


# ----- Main -----

def main():
    parser = argparse.ArgumentParser(description="Manual vs automatic notch, v1 pipeline.")
    parser.add_argument("--out", default="results/v1_comparison.csv")
    parser.add_argument("--detection-out", default="results/v1_detection.csv")
    parser.add_argument("--fig-dir", default="report/figures")
    parser.add_argument("--radius", type=int, default=NOTCH_RADIUS,
                        help="ideal notch radius for every method (default: auto_notch's)")
    parser.add_argument("--repeats", type=int, default=3, help="timing repeats (median)")
    parser.add_argument("--images", choices=("dev", "clean", "all"), default="all")
    parser.add_argument("--clean-dir", default=CLEAN_DIR)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    images = load_image_sets(args.images, args.clean_dir)
    rows = run_batch(images, NOISE_SETTINGS, v1_methods(args.radius), repeats=args.repeats)
    write_csv(rows, args.out)
    det = detection_rows(images, NOISE_SETTINGS)
    write_detection_csv(det, args.detection_out)
    print(f"Wrote {len(rows)} rows to {args.out} and {len(det)} rows to {args.detection_out}")

    if not args.no_figures:
        from pathlib import Path
        fig_dir = Path(args.fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        print("Saved", make_scatter(rows, fig_dir / "v1_scatter.png", args.radius))
        if "T1" in images:
            print("Saved", make_example(images, "T1", "N1", args.radius,
                                        fig_dir / "v1_T1_N1.png"))


if __name__ == "__main__":
    main()
