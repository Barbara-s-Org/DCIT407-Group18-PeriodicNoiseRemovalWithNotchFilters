"""FFT utilities: fft2, centred spectrum, inverse FFT, plots. Owner: Role 4 (issue [S1] R4).

Conventions:
- Images are 2D grayscale numpy arrays (any real dtype), typically on the 0..255 scale.
- Spectra are centred with np.fft.fftshift, so the DC term (zero frequency) sits at
  (rows // 2, cols // 2). Notch masks from src/filters.py use the same coordinates.
- Periodic noise appears as bright, symmetric spots away from the centre of the
  log-magnitude spectrum.
"""

import numpy as np


def _check_2d(img):
    """Return img as a float64 2D array, or raise ValueError."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}")
    return img


def fft2c(img):
    """Centred 2D FFT of a grayscale image.

    Args:
        img: 2D array (grayscale image).

    Returns:
        Complex 2D array, same shape as img, with the DC term at the centre.
    """
    return np.fft.fftshift(np.fft.fft2(_check_2d(img)))


def ifft2c(F):
    """Inverse of fft2c: undo the centring, inverse FFT, and keep the real part.

    Args:
        F: Centred complex spectrum (e.g. fft2c(img) * mask).

    Returns:
        Real float64 2D image. Values are not clipped; clip to 0..255 for display.
    """
    F = np.asarray(F)
    if F.ndim != 2:
        raise ValueError(f"Expected a 2D spectrum, got shape {F.shape}")
    return np.real(np.fft.ifft2(np.fft.ifftshift(F)))


def log_magnitude(F):
    """log(1 + |F|) of a spectrum, which makes small and large magnitudes visible together."""
    return np.log1p(np.abs(F))


def log_spectrum(img):
    """Centred log-magnitude spectrum of a grayscale image: log1p(|fft2c(img)|)."""
    return log_magnitude(fft2c(img))


def apply_mask(img, mask):
    """Multiply the centred spectrum of img by mask and return the real inverse FFT."""
    F = fft2c(img)
    mask = np.asarray(mask)
    if mask.shape != F.shape:
        raise ValueError(f"Shape mismatch: image {F.shape} vs mask {mask.shape}")
    return ifft2c(F * mask)


def plot_spectrum(img, ax=None, title="Log-magnitude spectrum"):
    """Show the centred log-magnitude spectrum of img on a matplotlib axis.

    Args:
        img: 2D grayscale image.
        ax: Optional matplotlib Axes; a new figure is created if omitted.
        title: Axis title.

    Returns:
        The matplotlib Axes used.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    ax.imshow(log_spectrum(img), cmap="gray")
    ax.set_title(title)
    ax.axis("off")
    return ax


def plot_before_after(before, after, titles=("Before", "After"), suptitle=None, path=None, zoom=None):
    """2 x 2 figure: images on top, their centred log-magnitude spectra below.

    Both spectra share one colour scale, so removed noise spikes show as dark spots
    and the two panels can be compared fairly.

    Args:
        before: 2D image before filtering (e.g. the noisy image).
        after: 2D image after filtering (e.g. ifft2c(fft2c(noisy) * mask)).
        titles: Labels for the before and after columns.
        suptitle: Optional figure title.
        path: If given, the figure is saved there (PNG, 150 dpi) and closed.
        zoom: If given, show only the spectrum within +/- zoom pixels of the centre,
            which makes single-pixel noise spikes visible.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    specs = [log_spectrum(before), log_spectrum(after)]
    if zoom is not None:
        r0, c0 = specs[0].shape[0] // 2, specs[0].shape[1] // 2
        specs = [s[max(r0 - zoom, 0):r0 + zoom + 1, max(c0 - zoom, 0):c0 + zoom + 1] for s in specs]
    vmin = min(s.min() for s in specs)
    vmax = max(s.max() for s in specs)

    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    for col, (img, spec, title) in enumerate(zip((before, after), specs, titles)):
        axes[0, col].imshow(np.clip(img, 0, 255), cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(title)
        axes[1, col].imshow(spec, cmap="gray", vmin=vmin, vmax=vmax)
        axes[1, col].set_title(f"{title}: log spectrum" + (f" (centre +/-{zoom})" if zoom else ""))
    for ax in axes.ravel():
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ----- Figures for the report (issue [S2] R4) -----
# Run from the repo root:  python -m src.fourier
# Noise follows docs/experiments.md section 2: (u, v, A) sines, seed 407, clip + round to uint8.
# The ideal notch at the true spike positions is the "after" image.

FIGURE_CASES = [
    ("clean_001", "N1", [(40, 0, 20)]),
    ("clean_002", "N2", [(48, 48, 25), (0, 64, 25)]),
    ("clean_003", "N2", [(48, 48, 25), (0, 64, 25)]),
]
NOTCH_RADIUS = 3
SPECTRUM_ZOOM = 96  # spikes sit at most 64 px from the centre


def make_figures(out_dir="report/figures", data_dir="data/clean", seed=407):
    """Save one before/after spectrum figure per case in FIGURE_CASES; return the paths."""
    from pathlib import Path

    from PIL import Image

    from src.filters import ideal_notch_mask

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, setting, components in FIGURE_CASES:
        clean = np.asarray(Image.open(Path(data_dir) / f"{name}.png").convert("L"), dtype=np.float64)
        rows, cols = clean.shape
        y, x = np.mgrid[0:rows, 0:cols]
        rng = np.random.default_rng(seed)
        noisy = clean.copy()
        for u, v, amplitude in components:
            phase = rng.uniform(0, 2 * np.pi)
            noisy += amplitude * np.sin(2 * np.pi * (u * x / cols + v * y / rows) + phase)
        noisy = np.clip(np.round(noisy), 0, 255)

        centers = [(rows // 2 + v, cols // 2 + u) for u, v, _ in components]
        restored = apply_mask(noisy, ideal_notch_mask(noisy.shape, centers, NOTCH_RADIUS))

        path = out_dir / f"spectrum_before_after_{name}_{setting}.png"
        plot_before_after(
            noisy, restored,
            titles=(f"Noisy ({setting})", f"Ideal notch, r={NOTCH_RADIUS}"),
            suptitle=f"{name}: spectrum before and after notch filtering",
            path=path,
            zoom=SPECTRUM_ZOOM,
        )
        paths.append(path)
    return paths


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    for p in make_figures():
        print(p)
