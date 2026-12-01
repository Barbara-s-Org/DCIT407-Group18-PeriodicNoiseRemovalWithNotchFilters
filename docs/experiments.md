# Experiment Plan

**Owner:** Role 9, Experiment and Comparison Analyst (Somuah Kofi Sasu, @KofiSasu)
**Issue:** [S1] R9, Sprint 1: Foundations (due Tue 1 Dec 2026)
**Status:** v1, agreed for Sprint 1 and Sprint 2. Changes go through a pull request.

This file fixes *what* we test on and *how* we compare, so every member uses the
same images, the same noise and the same numbers. If your code needs something
different, raise it in the group chat before changing this file.

---

## 1. The 5 development test images

We use 5 images that ship with **scikit-image** (already in `requirements.txt`).
Every member gets the same pixels offline with no downloads. These are for
development and tuning in Sprints 1 and 2. The full dataset from Role 2
(`data/clean/`) is used for the final results.

| ID | Image | Loader | Why it is in the set |
|----|-------|--------|----------------------|
| T1 | Camera (photo) | `skimage.data.camera()` | Standard photo with sharp edges and fine detail |
| T2 | Scanned page (document) | `skimage.data.page()`, resized (see below) | Our target use case: scanned or printed text |
| T3 | Moon | `skimage.data.moon()` | Smooth, low contrast. Stripes are very visible here |
| T4 | Brick wall | `skimage.data.brick()` | **Hard case.** It has real periodic texture of its own, so a filter or detector can wrongly remove real content |
| T5 | Grass | `skimage.data.grass()` | Lots of high-frequency texture that must survive filtering |

All images are **grayscale, 512 x 512, `uint8` (0 to 255)**. T1, T3, T4 and T5
already have this size. T2 is 191 x 384, so we resize it to a height of 512 while
keeping its proportions, then take the middle 512 columns. This keeps the text
from being stretched.

Licences: camera, brick and grass are CC0 according to their scikit-image
docstrings. Moon and page come bundled with scikit-image. Role 2 should
confirm their licence wording in `data/SOURCES.md`.

### Code to load them (copy into your notebook)

```python
import numpy as np
from skimage import data, transform

def load_test_image(name):
    """Return one of the 5 test images as a 512x512 uint8 grayscale array."""
    if name == "page":
        p = data.page().astype(float) / 255
        scale = 512 / p.shape[0]
        big = transform.resize(p, (512, round(p.shape[1] * scale)), anti_aliasing=True)
        left = (big.shape[1] - 512) // 2
        return np.clip(np.round(big[:, left:left + 512] * 255), 0, 255).astype(np.uint8)
    return getattr(data, name)()

TEST_IMAGES = {"T1": "camera", "T2": "page", "T3": "moon", "T4": "brick", "T5": "grass"}
images = {tid: load_test_image(name) for tid, name in TEST_IMAGES.items()}
```

---

## 2. The 2 noise settings

Periodic noise is one or more sine waves added to the image:

```
noise(x, y) = A * sin(2*pi*(u*x/W + v*y/H) + phase)
```

- `x` = column index (0 to W-1), `y` = row index (0 to H-1), W = H = 512
- `u`, `v` = how many full stripe cycles fit across the image horizontally and
  vertically (**cycles per image**)
- `A` = amplitude in grey levels (0 to 255 scale)
- `phase` = drawn from `numpy.random.default_rng(seed)`, uniform in [0, 2*pi)

We always pick **whole numbers for `u` and `v`**. The noise spike then falls exactly
on one FFT pixel, so we know the true answer for every filter and for the
peak detector. Non-whole numbers smear the spike over several pixels
("spectral leakage"). We will test that later as a harder case (Weeks 8 to 10).

| Setting | Description | Components (u, v, A) | Equivalent `freq`, `angle` for `add_stripes` |
|---------|-------------|----------------------|------------------------------------------|
| **N1: Mild stripes** | One set of vertical stripes | (40, 0, 20) | freq = 40 cycles/image (= 0.078125 cycles/pixel), angle = 0 degrees, amplitude = 20 |
| **N2: Moiré-like** | Two crossing patterns, diagonal + horizontal, stronger | (48, 48, 25) and (0, 64, 25) | ① freq = 48 x sqrt(2) ≈ 67.88 cycles/image, angle = 45 degrees, amplitude = 25; ② freq = 64 cycles/image, angle = 90 degrees, amplitude = 25 |

Rules for both settings:

1. Convert the clean image to float, add the noise, **clip to [0, 255]**, round,
   and store as `uint8` PNG. Clipping is part of the noise. It happens to a few
   percent of pixels in bright or dark areas and cannot be undone perfectly.
2. **Seed = 407** for the phase. With N2, draw the phases in the order
   listed (component ① first) from one generator.
3. N2 is made by adding the two components together (call `add_stripes`
   twice, or use the multi-frequency function from Sprint 2).

> **Note for Role 3 (noise) and Role 1 (interfaces):** the angle convention used
> here is "angle measured from the x-axis (columns) towards the y-axis (rows)",
> so 0 degrees = wave runs left to right = vertical stripes, and 90 degrees = horizontal
> stripes. If `docs/interfaces.md` uses a different convention or uses cycles per
> pixel, keep the **(u, v) values in the table**. They are the ground truth.

### Where the noise spikes are (ground truth)

In the **centred** spectrum (`np.fft.fftshift`) of a 512 x 512 image, the centre
(DC) is at pixel (row 256, col 256). The spikes are at these offsets from the
centre, given as (row, col):

| Setting | Spike offsets (row, col) | Absolute pixels (row, col) |
|---------|--------------------------|----------------------------|
| N1 | (0, +40), (0, -40) | (256, 296), (256, 216) |
| N2 | (+48, +48), (-48, -48), (+64, 0), (-64, 0) | (304, 304), (208, 208), (320, 256), (192, 256) |

- **Roles 5 and 6:** use these as the *manual* notch centres.
- **Role 7:** these are the true peaks for measuring the detection rate.

---

## 3. Sanity check: numbers measured on the 5 images

I generated both settings with the formula above and measured them against the clean
image. "Noisy" is the do-nothing baseline that every method must beat.
"Oracle" uses an ideal notch that zeroes a 3 x 3 block at each true spike. It is a
rough target for what a good filter should reach, not a method we report.

| Image | N1 noisy PSNR / SSIM | N1 oracle PSNR / SSIM | N2 noisy PSNR / SSIM | N2 oracle PSNR / SSIM | Clipped pixels (N1 / N2) |
|-------|------|------|------|------|------|
| T1 camera | 25.24 / 0.557 | 41.88 / 0.977 | 20.55 / 0.297 | 36.03 / 0.918 | 2.7% / 6.7% |
| T2 page   | 25.13 / 0.569 | 42.22 / 0.980 | 20.31 / 0.337 | 37.71 / 0.932 | 0.0% / 2.7% |
| T3 moon   | 25.14 / 0.395 | 53.52 / 0.998 | 20.20 / 0.130 | 48.74 / 0.997 | 0.1% / 0.2% |
| T4 brick  | 25.13 / 0.579 | 39.86 / 0.964 | 20.19 / 0.340 | 52.60 / 0.997 | 0.0% / 0.0% |
| T5 grass  | 25.14 / 0.910 | 47.44 / 0.999 | 20.22 / 0.716 | 46.20 / 0.999 | 0.1% / 0.6% |

PSNR is in dB, with `data_range=255`. If your noisy-image PSNR for N1 is not close to
25 dB, or for N2 not close to 20 dB, your noise does not match this plan.
(Theory: a sine of amplitude A has RMS A/sqrt(2), so N1 gives about
20*log10(255 / 14.1) ≈ 25.1 dB.)

What this already tells us:

- **T4 brick under N1** recovers worse (39.9 dB) than under N2 (52.6 dB). The brick
  texture has real energy near the N1 spike, so notching there also removes
  some of the wall. This is the case where filter size and automatic detection
  matter most.
- **T1 camera under N2** loses the most to clipping (6.7% of pixels). No
  frequency filter can fully undo clipping, so do not expect it to reach the others.

---

## 4. What we compare

| Factor | Levels |
|--------|--------|
| Filter type | Ideal, Butterworth, Gaussian |
| Peak finding | Manual (centres from section 2), Automatic (Role 7's detector) |
| Noise setting | N1, N2 (more types from Sprint 2 onwards) |
| Image | T1 to T5 now, full `data/clean/` set later |

That gives 3 x 2 = **6 methods**, plus the **noisy baseline** (no filtering), on each
image and noise setting. In Sprint 1 each person only needs to test their own module
on one image. The full grid starts in Sprint 2.

**Parameters to tune in Sprint 2** (on T1 to T5 only, then keep them fixed):
ideal radius, Butterworth radius and order `n`, Gaussian `sigma`. Record the chosen
values here once agreed.

| Parameter | Value tried | Chosen value |
|-----------|-------------|--------------|
| Ideal radius | TBD (Role 5) | TBD |
| Butterworth radius, order | TBD (Role 6) | TBD |
| Gaussian sigma | TBD (Role 6) | TBD |
| Detector threshold / DC exclusion radius | TBD (Role 7) | TBD |

---

## 5. Metrics and results format

- **PSNR** and **SSIM** against the clean image, using `skimage.metrics` with
  `data_range=255`. Higher is better for both.
- **Time** in seconds for the whole method (FFT + mask + inverse FFT, plus detection
  for automatic methods), using `time.perf_counter()`. Report the median of 3 runs.
- Before measuring, clip restored images to [0, 255]. Compare them as float (do not
  round to `uint8` first), so every method is measured the same way.

Every results CSV in `results/` uses these columns, so tables can be joined:

```
image_id, noise_setting, method, detection, psnr, ssim, time_s, params
```

Example row: `T1, N1, butterworth, manual, 38.21, 0.962, 0.014, "r=8;n=2"`
(`method` = `noisy` and `detection` = `none` for the baseline.)

---

## 6. Environment check (every member)

**Python 3.11, 3.12 or 3.13** is recommended. Older versions do not work with the
current numpy, and the newest release (3.14) may be missing ready-made packages for
some libraries. Run `py -0` to see which versions you have, and use that number in
the `py -3.xx` command below.

Set up from the repo folder:

```bash
# Windows (PowerShell or Command Prompt)
py -3.12 -m venv .venv
.venv\Scripts\activate
# (in Git Bash use instead:  source .venv/Scripts/activate)
python -m pip install --upgrade pip
pip install -r requirements.txt

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then run this check. It should print 9 versions and `ALL OK`:

```bash
python -c "import numpy, scipy, skimage, cv2, matplotlib, pandas, notebook, streamlit, pytest; [print(m.__name__, m.__version__) for m in (numpy, scipy, skimage, cv2, matplotlib, pandas, notebook, streamlit, pytest)]; from skimage import data; assert data.camera().shape == (512, 512); print('ALL OK')"
```

Common problems:

| Problem | Fix |
|---------|-----|
| `bash: .venvScriptsactivate: command not found` (Git Bash on Windows) | Git Bash needs forward slashes: `source .venv/Scripts/activate` |
| `py` or `python` is not recognised (Windows) | Reinstall Python from python.org and tick **"Add python.exe to PATH"** |
| `activate` is blocked: "running scripts is disabled" (PowerShell) | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then try again |
| `ModuleNotFoundError` inside Jupyter or VS Code | The notebook is using the wrong Python. Activate `.venv` before running `jupyter notebook`, or in VS Code pick the `.venv` kernel (top right of the notebook) |
| `No suitable Python runtime found` after `py -3.12 ...` | That version is not installed. Run `py -0` and use a listed 3.11, 3.12 or 3.13 instead |
| numpy fails to install or build | Python is too old or too new. Use 3.11, 3.12 or 3.13 |

Tick yourself off once the check prints `ALL OK` **and** `notebooks/pipeline.ipynb`
runs with *Restart and Run All*:

| # | Member | Check passes | Notebook runs |
|---|--------|:---:|:---:|
| 1 | Barbara | ☐ | ☐ |
| 2 | Roselyn | ☐ | ☐ |
| 3 | Henry | ☐ | ☐ |
| 4 | Samuel | ☐ | ☐ |
| 5 | Kelvin | ☐ | ☐ |
| 6 | Asante Yaw | ☐ | ☐ |
| 7 | Lambert | ☐ | ☐ |
| 8 | Solomon | ☐ | ☐ |
| 9 | Kofi | ☐ | ☐ |
| 10 | James | ☐ | ☐ |
| 11 | Thomas | ☐ | ☐ |

---

## 7. Pull request review checklist (Sprint 1)

When reviewing a Sprint 1 PR, check:

1. The PR description says `Closes #<issue>` and the branch is named `role<N>/sprint1-...`.
2. It only changes the author's own files (and only their own section in `src/filters.py`).
3. Function names and arguments match `docs/interfaces.md`.
4. It works on one test image from section 1. Pull the branch, run it, and look at the output.
5. Arrays go in and out as numpy arrays, with no hidden file reading or writing inside functions.
6. No notebook outputs or checkpoints are committed unless the notebook was run with *Restart and Run All*. No `.venv/` or large files are committed.
7. Short docstring on each function: what goes in, what comes out.

Leave a comment for anything that fails. Approve only when 1 to 4 pass.
