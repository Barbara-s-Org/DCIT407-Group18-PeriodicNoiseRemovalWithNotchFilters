# Noise parameters

**Owner:** Role 3, Noise Generator (Henry Ampomah, @henryampomah)
**Issues:** [S2] R3 and [S3] R3
**Code:** `src/noise.py` (noise functions), `src/generate_noisy.py` (writes `data/noisy/`)

This file records exactly how every image in `data/noisy/` was made, so anyone can
regenerate it and get the same pixels.

## 1. The formula

Every noise type is a sum of sine waves added to the clean image:

```
noisy = clip(round(clean + sum_k A_k * sin(2*pi*(u_k*x/W + v_k*y/H) + phase_k)), 0, 255)
```

- `x` = column, `y` = row, `W` = `H` = 512.
- `u`, `v` = whole numbers of cycles across the width and height, so each spike sits on one FFT pixel.
- `A` = amplitude in grey levels.
- The phases come from **one** `numpy.random.default_rng(407)` generator, one draw per
  component, in the order listed below.
- The waves are summed first, then clipped **once** and stored as 8-bit grayscale PNG.

This is the convention in `docs/experiments.md`, section 2.

## 2. The three noise types

| Setting | Type | Components (u, v, A) | Spike offsets from centre (row, col), plus mirrors | Expected PSNR |
|---------|------|----------------------|------------------------------------------|---------------|
| **N1** | Mild stripes | (40, 0, 20) | (0, 40) | ≈ 25.1 dB |
| **N2** | Moiré-like (two crossing patterns) | (48, 48, 25), (0, 64, 25) | (48, 48), (64, 0) | ≈ 20.2 dB |
| **N3** | Multi-frequency (three weaker patterns) | (24, 0, 15), (0, 96, 15), (80, −40, 15) | (0, 24), (96, 0), (−40, 80) | ≈ 22.9 dB |

Every spike also has a mirror at (−row, −col). Absolute pixel = (256 + row, 256 + col).
For N3 the six spikes are at (256, 280), (256, 232), (352, 256), (160, 256), (216, 336) and (296, 176).

N1 and N2 are copied unchanged from `docs/experiments.md`. **N3 is new and still a
proposal.** I chose it so that it:

- tests a filter on **three** spikes at once, including one close to DC (24 cycles) and one at high frequency (96 cycles);
- includes an **oblique** component with a negative `v`, which N1 and N2 do not;
- has no spike in the same place as N1 or N2 (a test checks this);
- sits between N1 and N2 in difficulty: RMS = 15·√(3/2) ≈ 18.4 grey levels, so about 22.9 dB.

Role 9: if you agree, please add N3 to the table in `docs/experiments.md`, section 2.

Phases for seed 407 (radians). Each setting draws from a fresh generator, so they all
start with the same value: N1 `1.004842`; N2 `1.004842; 1.610469`;
N3 `1.004842; 1.610469; 6.169129`. Every file's values are also in the `phases` column
of `metadata.csv`.

## 3. The files

- `data/noisy/<clean name>_<setting>.png`, for example `clean_001_N2.png`:
  50 clean images × 3 settings = **150 images**, 512 × 512, 8-bit grayscale (about 22 MB).
- `data/noisy/metadata.csv`, one row per image:

| Column | Meaning |
|--------|---------|
| `noisy_file`, `clean_file`, `image_id` | File names, and the clean image's name without `.png` |
| `noise_setting`, `description` | N1, N2 or N3 and a short label |
| `seed` | 407 for every file |
| `components` | `(u,v,A)` in the order the phases were drawn |
| `phases` | The phase used for each component, in radians |
| `spike_offsets` | `(row,col)` of one spike in each mirrored pair |
| `clipped_pct` | Percentage of pixels clipped to 0 or 255 |
| `psnr`, `ssim` | Noisy image compared with the clean image (do-nothing baseline) |
| `pixels_sha256` | Hash of the raw pixels, independent of how the PNG was compressed |

## 4. Reproducibility

Regenerate everything, or check the files without rewriting them:

```bash
python -m src.generate_noisy            # writes data/noisy/ and metadata.csv
python -m src.generate_noisy --check    # prints "reproducible: all files match"
```

`--check` rebuilds every image from its clean file and seed and compares every pixel.
It passed for all 150 files on the machine that generated them. The tests in
`tests/test_noise.py` also confirm:

- the same seed gives identical output, and a different seed changes it;
- the recorded phases are the ones actually used;
- `make_noisy` gives exactly the same pixels as `src.batch_eval._make_noisy`, so the
  stored files match what `batch_eval` and `v1_table` build in memory;
- each setting's FFT spikes are at the positions in the table above.

## 5. Measured on the 50 images

| Setting | Mean PSNR (min to max) | Mean SSIM | Median clipped pixels |
|---------|------------------------|-----------|-----------------------|
| N1 | 25.44 dB (25.13 to 27.83) | 0.55 | 2.4% |
| N2 | 20.74 dB (20.19 to 23.00) | 0.29 | 5.8% |
| N3 | 23.29 dB (22.85 to 25.61) | 0.43 | 3.5% |

**Heavy clipping on dark images.** `clean_005` is 95% near-black (mean grey level 7), so
about 43% of its pixels are clipped to 0 under every setting. `clean_003`, `clean_027`
and `clean_040` clip 29% to 33% of their pixels. Clipping removes part of the noise, which
is why these images have a *higher* noisy PSNR than the rest. No frequency filter can
fully undo it. Keep this in mind when reading per-image results, or consider reporting
them separately.

## 6. Python API

```python
from src.noise import add_stripes, add_moire, add_multi_frequency, make_noisy, NOISE_SETTINGS

add_stripes(img, freq, angle, amplitude, seed=None, clip=True)        # one stripe set (Sprint 1)
add_moire(img, freq1, angle1, freq2, angle2, amplitude, seed=None, clip=True)  # two crossing sets
add_multi_frequency(img, components, seed=None, clip=True)            # any list of (u, v, A)
make_noisy(img, "N3", seed=407)                                       # a named setting, uint8
```
