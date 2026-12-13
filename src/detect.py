
"""Automatic peak detection and notch filtering.
Owner: Role 7.
"""

import numpy as np
from skimage.feature import peak_local_max
from src.filters import ideal_notch_mask


def find_peaks(
    spectrum: np.ndarray,
    dc_radius: int = 10,
    min_distance: int = 10,
    threshold_rel: float = 0.6,
) -> np.ndarray:
    """Detect periodic noise peaks while ignoring low frequencies."""

    if spectrum.ndim != 2:
        raise ValueError("Expected a 2D spectrum.")

    if dc_radius < 0 or min_distance < 1:
        raise ValueError("Invalid detection radius or minimum distance.")

    if not 0 < threshold_rel <= 1:
        raise ValueError("threshold_rel must be between 0 and 1.")

    masked_spectrum = spectrum.astype(np.float64, copy=True)

    if not np.all(np.isfinite(masked_spectrum)):
        raise ValueError("Spectrum must contain finite values.")

    rows, cols = masked_spectrum.shape
    center_r, center_c = rows // 2, cols // 2

    y, x = np.ogrid[:rows, :cols]
    distance_squared = (
        (y - center_r) ** 2 + (x - center_c) ** 2
    )

    dc_mask = distance_squared <= dc_radius ** 2
    masked_spectrum[dc_mask] = 0.0

    if masked_spectrum.max() <= 0:
        return np.empty((0, 2), dtype=int)

    coordinates = peak_local_max(
        masked_spectrum,
        min_distance=min_distance,
        threshold_rel=threshold_rel,
        exclude_border=False,
    )

    # Ensure that each detected peak has its symmetric partner.
    peak_set = {tuple(map(int, point)) for point in coordinates}

    for r, c in list(peak_set):
        symmetric = (2 * center_r - r, 2 * center_c - c)

        if 0 <= symmetric[0] < rows and 0 <= symmetric[1] < cols:
            peak_set.add(symmetric)

    if not peak_set:
        return np.empty((0, 2), dtype=int)

    return np.array(sorted(peak_set), dtype=int)


def auto_notch(
    img: np.ndarray,
    dc_radius: int = 10,
    min_distance: int = 10,
    threshold_rel: float = 0.6,
    notch_radius: float = 5,
) -> np.ndarray:
    """Automatically detect and remove periodic noise from an image."""

    if img.ndim != 2:
        raise ValueError("Expected a grayscale 2D image.")

    if img.size == 0:
        raise ValueError("Image cannot be empty.")

    if not np.all(np.isfinite(img)):
        raise ValueError("Image must contain finite values.")

    # Calculate the Fourier transform.
    spectrum = np.fft.fft2(img)
    shifted = np.fft.fftshift(spectrum)

    # Calculate the log-magnitude spectrum.
    magnitude = np.log1p(np.abs(shifted))

    # Detect periodic noise peaks.
    peaks = find_peaks(
        magnitude,
        dc_radius=dc_radius,
        min_distance=min_distance,
        threshold_rel=threshold_rel,
    )

    # Create symmetric ideal notch-reject mask.
    mask = ideal_notch_mask(
        shifted.shape,
        peaks,
        radius=notch_radius,
    )

    # Apply the mask and reconstruct the image.
    filtered_shifted = shifted * mask
    filtered = np.fft.ifft2(np.fft.ifftshift(filtered_shifted))

    return np.real(filtered)
