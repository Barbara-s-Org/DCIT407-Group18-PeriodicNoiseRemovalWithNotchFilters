"""Notch filters.

Role 5 owns the ideal notch section, Role 6 owns the Butterworth and Gaussian
section. Keep code inside the relevant section to avoid merge conflicts.
"""

import numpy as np


# ===== IDEAL NOTCH (Role 5, issue [S1] R5) =====

def ideal_notch_mask(shape, centers, radius):
    """Create an ideal notch-reject mask for a centred Fourier spectrum.

    Every supplied frequency centre and its symmetric partner are rejected.
    Pixels whose Euclidean distance from either centre is <= radius are set
    to zero; all other pixels remain one. Coordinates are (row, column).

    Args:
        shape: Image/spectrum shape (rows, columns).
        centers: Iterable of (row, column) frequency-spike coordinates.
        radius: Notch radius (non-negative).

    Returns:
        A float mask containing only 0.0 and 1.0, matching shape[:2].
    """
    if radius < 0:
        raise ValueError("radius must be non-negative")
    rows, cols = shape[:2]
    y, x = np.ogrid[:rows, :cols]
    mask = np.ones((rows, cols), dtype=float)

    mid_r, mid_c = rows // 2, cols // 2
    expanded_centers = set()
    for r, c in centers:
        r, c = round(r), round(c)
        expanded_centers.add((r, c))
        expanded_centers.add((2 * mid_r - r, 2 * mid_c - c))

    for r, c in expanded_centers:
        distance = np.sqrt((y - r) ** 2 + (x - c) ** 2)
        mask[distance <= radius] = 0.0

    return mask


# ===== BUTTERWORTH AND GAUSSIAN NOTCH (Role 6, issue [S1] R6) =====

def _notch_centers(shape, centers):
    """Return given notch centres and their symmetric partners.

    Coordinates are (row, column) in the fftshift-centred spectrum.
    """
    rows, cols = shape[:2]
    mid_r, mid_c = rows // 2, cols // 2
    expanded = set()
    for r, c in centers:
        r, c = round(r), round(c)
        expanded.add((r, c))
        expanded.add((2 * mid_r - r, 2 * mid_c - c))
    return expanded


def butterworth_notch_mask(shape, centers, radius, order=2):
    """Create a Butterworth notch-reject mask for a centred Fourier spectrum.

    Args:
        shape: Image/spectrum shape (rows, columns).
        centers: Iterable of (row, column) frequency-spike coordinates.
        radius: Notch radius (positive).
        order: Butterworth filter order (positive integer).

    Returns:
        A float mask with values in [0, 1], matching shape[:2].
    """
    if radius <= 0 or order <= 0:
        raise ValueError("radius and order must be positive")
    rows, cols = shape[:2]
    y, x = np.ogrid[:rows, :cols]
    mask = np.ones((rows, cols), dtype=float)

    for r, c in _notch_centers(shape, centers):
        distance = np.sqrt((y - r) ** 2 + (x - c) ** 2)
        # Avoid division by zero at the notch centre.
        factor = 1.0 / (1.0 + (radius / np.maximum(distance, 1e-12)) ** (2 * order))
        mask *= factor

    return mask


def gaussian_notch_mask(shape, centers, sigma):
    """Create a Gaussian notch-reject mask for a centred Fourier spectrum.

    Args:
        shape: Image/spectrum shape (rows, columns).
        centers: Iterable of (row, column) frequency-spike coordinates.
        sigma: Gaussian notch width (positive).

    Returns:
        A float mask with values in [0, 1], matching shape[:2].
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    rows, cols = shape[:2]
    y, x = np.ogrid[:rows, :cols]
    mask = np.ones((rows, cols), dtype=float)

    for r, c in _notch_centers(shape, centers):
        distance_squared = (y - r) ** 2 + (x - c) ** 2
        factor = 1.0 - np.exp(-distance_squared / (2.0 * sigma ** 2))
        mask *= factor

    return mask
