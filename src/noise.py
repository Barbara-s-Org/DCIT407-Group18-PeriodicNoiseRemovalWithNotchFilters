"""Noise generation: stripes, moire and multi-frequency patterns. Owner: Role 3 (issues [S1]-[S3] R3).

Conventions follow docs/experiments.md, section 2:

    noise(x, y) = A * sin(2*pi*(u*x/W + v*y/H) + phase)

- x = column index, y = row index, W = width, H = height.
- u, v = whole stripe cycles across the width and height (cycles per image).
- freq and angle describe the same wave in polar form:
  u = freq * cos(angle), v = freq * sin(angle), with the angle measured from the
  x-axis (columns) towards the y-axis (rows). 0 degrees = vertical stripes,
  90 degrees = horizontal stripes.
- phase is drawn uniformly from [0, 2*pi) with numpy.random.default_rng(seed).
"""

import numpy as np


def stripe_uv(freq, angle):
    """Convert (freq in cycles/image, angle in degrees) to (u, v) cycles per image.

    Values within 1e-9 of a whole number are snapped to it, so for example
    freq = 48*sqrt(2), angle = 45 gives exactly (48, 48) and the FFT spike falls
    on a single pixel.
    """
    theta = np.deg2rad(angle)
    uv = []
    for c in (freq * np.cos(theta), freq * np.sin(theta)):
        r = round(c)
        uv.append(float(r) if abs(c - r) < 1e-9 else float(c))
    return uv[0], uv[1]


def add_stripes(img, freq, angle, amplitude, seed=None, clip=True):
    """Add one set of sinusoidal stripes to an image.

    Args:
        img: 2-D grayscale array (H, W), or (H, W, C), in grey levels 0..255.
        freq: number of stripe cycles across the image along the wave direction
            (cycles per image). Example: 40 gives 40 stripes.
        angle: wave direction in degrees, from the x-axis towards the y-axis.
            0 = vertical stripes, 90 = horizontal stripes, 45 = diagonal.
        amplitude: peak height of the sine wave in grey levels.
        seed: int, None, or a numpy Generator. Used to draw the phase. Pass the same
            Generator to several calls to draw their phases in order from one
            stream (as setting N2 requires).
        clip: if True (default), clip to [0, 255], round and return uint8, as the
            experiment plan stores noisy images. If False, return the raw float64
            sum, which is useful when adding several components before clipping.

    Returns:
        New array with the same shape as img: uint8 if clip else float64.
        The input image is not modified.
    """
    img = np.asarray(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"img must be 2-D (H, W) or 3-D (H, W, C), got shape {img.shape}")

    rows, cols = img.shape[:2]
    u, v = stripe_uv(freq, angle)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi)

    y, x = np.mgrid[0:rows, 0:cols]
    noise = amplitude * np.sin(2 * np.pi * (u * x / cols + v * y / rows) + phase)
    if img.ndim == 3:
        noise = noise[:, :, None]

    noisy = img.astype(np.float64) + noise
    if clip:
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
    return noisy


# ----- Sprint 2: moire-like and multi-frequency noise -----

NOISE_SEED = 407

# Noise settings as (u, v, A) components: u, v in whole cycles per image, A in grey levels.
# N1 and N2 are fixed by docs/experiments.md, section 2. N3 is Role 3's third noise type
# (Sprint 3); its parameters and the reasons for them are in docs/noise_parameters.md.
NOISE_SETTINGS = {
    "N1": [(40, 0, 20)],
    "N2": [(48, 48, 25), (0, 64, 25)],
    "N3": [(24, 0, 15), (0, 96, 15), (80, -40, 15)],
}

NOISE_DESCRIPTIONS = {
    "N1": "Mild stripes: one set of vertical stripes",
    "N2": "Moire-like: two crossing patterns, diagonal + horizontal",
    "N3": "Multi-frequency: three weaker patterns, low vertical + high horizontal + oblique",
}


def uv_to_freq_angle(u, v):
    """Convert (u, v) cycles per image to add_stripes' (freq, angle in degrees)."""
    return float(np.hypot(u, v)), float(np.degrees(np.arctan2(v, u)))


def draw_phases(n, seed=NOISE_SEED):
    """The n phases that add_multi_frequency draws for the given seed, in component order.

    Used to record the phases in metadata. It draws from the generator exactly as
    add_stripes does (one uniform draw in [0, 2*pi) per component).
    """
    rng = np.random.default_rng(seed)
    return [float(rng.uniform(0, 2 * np.pi)) for _ in range(n)]


def add_multi_frequency(img, components, seed=None, clip=True):
    """Add several sine waves to an image, drawing their phases from one generator.

    Args:
        img: 2-D grayscale array (H, W), or (H, W, C), in grey levels 0..255.
        components: list of (u, v, A): u, v = cycles per image across the width and
            height (whole numbers put each FFT spike on one pixel), A = amplitude in
            grey levels. Phases are drawn in list order, as docs/experiments.md requires.
        seed: int, None, or a numpy Generator.
        clip: if True (default), clip the sum once to [0, 255], round and return
            uint8. If False, return the float64 sum.

    Returns:
        New array with the same shape as img. The input is not modified.
    """
    if len(components) == 0:
        raise ValueError("components must contain at least one (u, v, A) tuple")
    rng = np.random.default_rng(seed)
    noisy = np.asarray(img, dtype=np.float64)
    for component in components:
        if len(component) != 3:
            raise ValueError(f"each component must be (u, v, A), got {component!r}")
        u, v, amplitude = component
        freq, angle = uv_to_freq_angle(u, v)
        noisy = add_stripes(noisy, freq, angle, amplitude, seed=rng, clip=False)
    if clip:
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
    return noisy


def add_moire(img, freq1, angle1, freq2, angle2, amplitude, seed=None, clip=True):
    """Add a moire-like pattern: two crossing stripe sets of equal amplitude.

    Args:
        img: 2-D grayscale array (H, W), or (H, W, C), in grey levels 0..255.
        freq1, angle1: first stripe set, as in add_stripes (cycles per image, degrees).
        freq2, angle2: second stripe set. Use a different angle so the two cross.
        amplitude: amplitude of each stripe set in grey levels.
        seed: int, None, or a numpy Generator. The two phases are drawn in order.
        clip: as in add_multi_frequency.

    Setting N2 is add_moire(img, 48 * sqrt(2), 45, 64, 90, 25, seed=407).
    """
    rng = np.random.default_rng(seed)
    noisy = add_stripes(img, freq1, angle1, amplitude, seed=rng, clip=False)
    noisy = add_stripes(noisy, freq2, angle2, amplitude, seed=rng, clip=False)
    if clip:
        return np.clip(np.round(noisy), 0, 255).astype(np.uint8)
    return noisy


def make_noisy(img, setting, seed=NOISE_SEED):
    """Apply one of the named noise settings ("N1", "N2", "N3") and return uint8.

    Gives exactly the same pixels as src.batch_eval._make_noisy for the same seed.
    """
    if setting not in NOISE_SETTINGS:
        raise ValueError(f"unknown noise setting {setting!r}; choose from {list(NOISE_SETTINGS)}")
    return add_multi_frequency(img, NOISE_SETTINGS[setting], seed=seed, clip=True)


def spike_offsets(components):
    """Ground-truth spike offsets (row, col) from the centre of the centred spectrum.

    Lists both members of each symmetric pair, e.g. N1 -> [(0, 40), (0, -40)].
    """
    offsets = []
    for u, v, _ in components:
        offsets += [(int(v), int(u)), (-int(v), -int(u))]
    return offsets


if __name__ == "__main__":
    # Quick visual check on one image: python -m src.noise [path/to/image.png]
    import sys
    from pathlib import Path

    import matplotlib.pyplot as plt
    from PIL import Image

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/clean/clean_001.png")
    clean = np.asarray(Image.open(path).convert("L"))
    noisy = add_stripes(clean, freq=40, angle=0, amplitude=20, seed=407)  # setting N1

    mse = np.mean((clean.astype(float) - noisy.astype(float)) ** 2)
    print(f"{path.name}: shape {clean.shape}, PSNR = {10 * np.log10(255 ** 2 / mse):.2f} dB")

    spectrum = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(noisy.astype(float)))))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, im, title in zip(axes, (clean, noisy, spectrum),
                             ("Clean", "N1 stripes (freq=40, angle=0, A=20)", "log |FFT| of noisy")):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
