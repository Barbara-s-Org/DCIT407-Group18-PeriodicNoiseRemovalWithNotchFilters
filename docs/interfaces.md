# Shared module interfaces

**Owner:** Role 1 – Project Lead and Integrator
**Sprint:** 1 – Foundations
**Purpose:** Keep module boundaries and array conventions consistent across the team.

## Shared conventions

- Images are 2-D grayscale NumPy arrays with shape `(rows, columns)`.
- Image intensities use the 0–255 scale. Functions return arrays/results and do not read or write files unless explicitly documented.
- Fourier spectra are centred (`fftshift`); the DC coordinate is `(rows // 2, columns // 2)`.
- Frequency coordinates passed to notch masks are `(row, column)` positions in that centred spectrum.
- Every function validates incompatible shapes or invalid parameter values with `ValueError`.

## Noise generation – Role 3 (`src/noise.py`)

```python
add_stripes(img, freq, angle, amplitude, seed) -> np.ndarray
```

Adds one sine wave to a grayscale image and returns a float64 array. `freq` is cycles per image; `angle` is degrees measured from the positive column axis toward the positive row axis (0° gives vertical stripes, 90° horizontal stripes). `seed` may be an integer or an existing `numpy.random.Generator`. Use a shared generator for successive independent phases in multi-tone noise. Clipping/rounding is the caller's responsibility.

## Fourier utilities – Role 4 (`src/fourier.py`)

```python
fft2c(img) -> np.ndarray        # centred complex 2-D FFT
ifft2c(F) -> np.ndarray         # real inverse of a centred spectrum
log_magnitude(F) -> np.ndarray  # log1p(abs(F))
log_spectrum(img) -> np.ndarray # centred log-magnitude spectrum
apply_mask(img, mask) -> np.ndarray
plot_spectrum(img, ax=None, title="Log-magnitude spectrum")
```

`fft2c` is the project's canonical equivalent of the shorthand `fft_spectrum` used in the task description. `log_spectrum` returns the display-ready log magnitude; it is not the complex FFT.

## Notch masks – Roles 5 and 6 (`src/filters.py`)

```python
ideal_notch_mask(shape, centers, radius) -> np.ndarray
butterworth_notch_mask(shape, centers, radius, order=2) -> np.ndarray
gaussian_notch_mask(shape, centers, sigma) -> np.ndarray
```

`centers` contains `(row, column)` coordinates in the centred spectrum. Each implementation adds the symmetric partner of each supplied centre. Masks have the same spatial shape as the image/spectrum and values in `[0, 1]`.

## Peak detection – Role 7 (`src/detect.py`)

```python
find_peaks(spectrum, dc_radius=10, min_distance=10, threshold_rel=0.6) -> np.ndarray
auto_notch(img, dc_radius=10, min_distance=10, threshold_rel=0.6, notch_radius=5) -> np.ndarray
```

`find_peaks` is the implementation name corresponding to `detect_peaks` in the task description. It accepts a 2-D centred spectrum (normally `log_spectrum(img)`) and returns an `N x 2` integer array of symmetric `(row, column)` peak coordinates. `auto_notch` returns the filtered image.

## Quality metrics – Role 8 (`src/metrics.py`)

```python
psnr(clean, test) -> float
ssim(clean, test) -> float
timed(fn, *args, repeats=1, **kwargs) -> (result, median_seconds)
evaluate(clean, test) -> {"psnr": float, "ssim": float}
```

Metrics use `data_range=255`; the restored/test image is clipped to `[0, 255]` before comparison. Higher PSNR and SSIM are better.

## Imports

Use package imports from the repository root, for example:

```python
from src.noise import add_stripes
from src.fourier import fft2c, ifft2c, log_spectrum, apply_mask
from src.filters import ideal_notch_mask, butterworth_notch_mask, gaussian_notch_mask
from src.detect import find_peaks, auto_notch
from src.metrics import psnr, ssim, timed, evaluate
```
