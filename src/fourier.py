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
