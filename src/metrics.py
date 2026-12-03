"""PSNR, SSIM and timing. Owner: Role 8 (issue [S1] R8).

Conventions (see docs/experiments.md, section 5):
- Images are grayscale numpy arrays on the 0..255 scale, compared with data_range=255.
- The test (restored) image is clipped to [0, 255] and compared as float, not rounded
  to uint8, so every method is measured the same way.
- Higher is better for both PSNR (dB) and SSIM (at most 1.0).
"""

import time

import numpy as np
from skimage.metrics import structural_similarity

DATA_RANGE = 255.0


def _prepare(clean, test):
    """Return clean and test as float64 arrays after checking shapes and clipping test.

    Raises:
        ValueError: if the shapes differ.
    """
    clean = np.asarray(clean, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    if clean.shape != test.shape:
        raise ValueError(f"Shape mismatch: clean {clean.shape} vs test {test.shape}")
    # A restored image can overshoot 0..255 after the inverse FFT; clip it like a display would.
    return clean, np.clip(test, 0.0, DATA_RANGE)


def mse(clean, test):
    """Mean squared error between two images on the 0..255 scale.

    Args:
        clean: Reference image (2D array, 0..255).
        test: Image to score, same shape as clean. Clipped to [0, 255] first.

    Returns:
        The mean of (clean - test)**2 as a float.
    """
    clean, test = _prepare(clean, test)
    return float(np.mean((clean - test) ** 2))


def psnr(clean, test):
    """Peak signal-to-noise ratio in dB: 10 * log10(255**2 / MSE).

    Args:
        clean: Reference image (2D array, 0..255).
        test: Image to score, same shape as clean. Clipped to [0, 255] first.

    Returns:
        PSNR in dB as a float. Identical images return float('inf').
    """
    error = mse(clean, test)
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10(DATA_RANGE ** 2 / error))


def ssim(clean, test):
    """Structural similarity index (scikit-image, data_range=255).

    Args:
        clean: Reference image (2D array, 0..255, at least 7x7).
        test: Image to score, same shape as clean. Clipped to [0, 255] first.

    Returns:
        SSIM as a float, at most 1.0 (1.0 means identical).
    """
    clean, test = _prepare(clean, test)
    return float(structural_similarity(clean, test, data_range=DATA_RANGE))


def timed(fn, *args, repeats=1, **kwargs):
    """Call fn(*args, **kwargs) and measure how long it takes with time.perf_counter().

    Args:
        fn: The function to time, e.g. a whole filtering method.
        *args, **kwargs: Passed straight to fn.
        repeats: How many times to run fn. The median time is reported
            (docs/experiments.md asks for the median of 3 runs).

    Returns:
        (result, seconds): the result of the last call, and the median time in seconds.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    times = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        times.append(time.perf_counter() - start)
    return result, float(np.median(times))


def evaluate(clean, test):
    """Score one restored image against its clean original.

    Returns:
        A dict {"psnr": float, "ssim": float}, ready to become a row of a results CSV.
    """
    return {"psnr": psnr(clean, test), "ssim": ssim(clean, test)}
