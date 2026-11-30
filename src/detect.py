"""Automatic peak detection in the spectrum. Owner: Role 7 (issue [S1] R7)."""
import numpy as np
from skimage.feature import peak_local_max


def find_peaks(
    spectrum: np.ndarray,
    dc_radius: int = 10,
    min_distance: int = 10,
    threshold_rel: float = 0.6,
) -> np.ndarray:
    """
    Detect bright local maxima (periodic noise peaks) in a 2D shifted magnitude spectrum,
    ignoring the central DC component.

    Parameters
    ----------
    spectrum : np.ndarray
        2D shifted frequency magnitude spectrum (typically log-scaled).
    dc_radius : int, optional
        Radius (in pixels) around the center DC peak to ignore. Default is 10.
    min_distance : int, optional
        Minimum number of pixels separating peaks. Default is 10.
    threshold_rel : float, optional
        Minimum intensity of peaks, calculated as `max(masked_spectrum) * threshold_rel`.
        Default is 0.6.

    Returns
    -------
    np.ndarray
        Array of (row, col) peak coordinates with shape (N, 2).
    """
    if spectrum.ndim != 2:
        raise ValueError(f"Expected a 2D spectrum array, got shape {spectrum.shape}")

    # Work on a copy so we don't mutate the caller's spectrum
    masked_spectrum = spectrum.astype(np.float64, copy=True)

    rows, cols = masked_spectrum.shape
    center_r, center_c = rows // 2, cols // 2

    # Create a circular mask around the center (DC component) and suppress it
    y_grid, x_grid = np.ogrid[:rows, :cols]
    dc_mask = (y_grid - center_r) ** 2 + (x_grid - center_c) ** 2 <= dc_radius**2
    masked_spectrum[dc_mask] = masked_spectrum.min()

    # Detect local maxima in the remaining spectrum
    coordinates = peak_local_max(
        masked_spectrum,
        min_distance=min_distance,
        threshold_rel=threshold_rel,
    )

    return coordinates