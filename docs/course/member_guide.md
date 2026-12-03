# Member Guide: How to Approach Your Task

> Transcribed from *Group18_Member_Guide.pdf* (Sprint 1 edition). Covers Sprint 1, due Tuesday
> 1 December 2026. Your GitHub issue is your to-do list; this guide says how to go about it.

## What the issues do and what this guide does

Your **GitHub issue** tells you **what** to deliver, the due date and who reviews it. This guide
tells you **how** to go about it: the Git steps, the shared rules that make everyone's code fit
together, and a starting approach for each role. If the two ever disagree, ask in the group chat.
Sprint 2 and 3 tasks appear in GitHub when they are released.

## The idea in one minute

Periodic noise (stripes or moiré) shows up as a few **bright spots** in the image's frequency
spectrum. Our pipeline is: **add noise** to a clean image, take the **FFT**, **find the spots**,
build a **notch mask** that blocks them, multiply it with the spectrum, take the **inverse FFT**,
and **measure** how close the result is to the clean image with PSNR and SSIM. Each of you builds
one piece of this chain.

## Your Git routine for every task

1. Open your issue on GitHub and reply `started`. Read the **Start here** hint and the **Done when** line.
2. Get the latest code and make your own branch (use your role number and a short name):
   ```
   git pull
   git checkout -b role3/sprint1-add-stripes
   ```
3. Do your work in **your own file** only. Run it and look at the result before you commit.
4. Save and push your work:
   ```
   git add src/noise.py tests/test_noise.py
   git commit -m "Add add_stripes with seed option"
   git push -u origin role3/sprint1-add-stripes
   ```
5. On GitHub click **Compare & pull request**. In the description write `Closes #123` (your issue
   number) and ask your reviewer to look at it.
6. **You review the role before you:** Role 2 reviews Role 1, Role 3 reviews Role 2, and so on.
   Role 1 reviews Role 11. Check that it runs, the names match `docs/interfaces.md`, then approve
   and merge.
7. Never push to `main`. Never edit someone else's file without telling them.

> **Stuck for more than an hour?** Comment `blocked` on your issue and post in the group chat.
> Asking early is expected and is not a problem.

## Shared rules so our code fits together

These are proposed defaults. The Project Lead (Role 1) can change them, but whatever is decided
goes in `docs/interfaces.md` and everyone follows it.

| Topic | Rule |
|-------|------|
| Images | A 2D numpy array of floats, grayscale, values **0 to 255**, shape (height, width). |
| Spectrum | Complex array, **centred** with fftshift. Centre is at (H//2, W//2). |
| Coordinates | A point is (row, col) in the centred spectrum. Notch centres are a list of (row, col). |
| Masks | Same shape as the image. **1 = keep, 0 = remove**. Applied as `F * mask`. |
| Metrics | Both images in 0-255 and compared with `data_range=255`. |
| Files | Each src file has one owner. Do not rename functions without asking. |

## Proposed function names

```
noise.py    add_stripes(img, freq, angle_deg, amplitude, seed=None) -> img
fourier.py  fft2c(img) -> F      spectrum_log(F) -> 2D array      ifft2c(F) -> img
filters.py  ideal_notch_mask(shape, centers, radius) -> mask
            butterworth_notch_mask(shape, centers, radius, order=2) -> mask
            gaussian_notch_mask(shape, centers, sigma) -> mask
detect.py   find_peaks(spectrum_log, num_peaks=None, min_distance=10) -> [(row, col), ...]
metrics.py  psnr(clean, test) -> float      ssim(clean, test) -> float
            timed(fn, *args) -> (result, seconds)
```

## A small test is part of done

Put a tiny test in `tests/` and run it from the repo folder with `python -m pytest`. Example for
the FFT round trip:

```python
# tests/test_fourier.py
import numpy as np
from src.fourier import fft2c, ifft2c

def test_round_trip():
    img = np.random.default_rng(0).random((64, 64)) * 255
    assert np.allclose(ifft2c(fft2c(img)), img)
```

## Role by role: Sprint 1 approach

Everything here is a starting point, so use your own judgement and ask if something is unclear.

### Role 1: Project Lead and Integrator | Barbara

- **Goal:** Give everyone the same function names, and set up the notebook that will join all the pieces.
- **Approach:**
  1. Read the shared rules above. Adjust them if needed and save them as `docs/interfaces.md`.
     **Post it in the group chat in the first few hours**, because everyone else builds on it.
  2. Create `notebooks/pipeline.ipynb` with these headings: Load image, Add noise, FFT and
     spectrum, Build notch mask, Apply filter, Evaluate. Leave the cells as TODO for now.
  3. The folders and `requirements.txt` already exist, so there is nothing to build there.
  4. Check pull requests every day and tell people early if a function name differs from interfaces.md.
- **Done when:** `docs/interfaces.md` and the empty skeleton notebook are merged and the team knows.
- **Watch out:** Do not write other people's modules. Your job this sprint is to unblock them.

### Role 2: Dataset Curator | Roselyn

- **Goal:** 20 clean grayscale images, 512 x 512, with their sources recorded.
- **Approach:**
  1. Pick a mix: text documents, portraits, buildings, nature, textures.
  2. Use your own photos or scans, or images that are public domain or CC0. Note where each one came from.
  3. Convert each with Pillow: open, `convert('L')`, `resize((512, 512))`, then save as PNG named
     `clean_001.png`, `clean_002.png` and so on in `data/clean/`.
  4. Create `data/SOURCES.md` with a table: file name, source, licence.
- **Done when:** 20 images are in `data/clean/` and every one is listed in SOURCES.md.
- **Watch out:** Avoid images with stripes already in them (blinds, fabrics, screen photos). They
  confuse the experiment. Do not use images you are not allowed to share.

### Role 3: Noise Generator | Henry

- **Goal:** A function `add_stripes` that adds repeatable stripe noise to an image.
- **Approach:**
  1. Make a grid of x and y positions with `np.meshgrid`.
  2. Noise = `amplitude * sin(2 * pi * freq * (x * cos(angle) + y * sin(angle)))`. Try freq between
     0.02 and 0.2 cycles per pixel and amplitude 20 to 40.
  3. Return the image plus noise, clipped to 0-255 with `np.clip`. Use
     `np.random.default_rng(seed)` if you add anything random.
  4. Test on one image, look at the result, and save a before/after picture.
- **Done when:** `add_stripes` is merged in `src/noise.py` and your test shows a clearly striped image.
- **Watch out:** Too low a frequency looks like uneven lighting, not stripes. Forgetting to clip gives odd colours.

### Role 4: Fourier Analyst | Samuel

- **Goal:** Functions to move an image into the centred spectrum and back, and to display the spectrum.
- **Approach:**
  1. `fft2c(img) = np.fft.fftshift(np.fft.fft2(img))`
  2. `spectrum_log(F) = np.log1p(np.abs(F))` (this is what you plot).
  3. `ifft2c(F) = np.real(np.fft.ifft2(np.fft.ifftshift(F)))`
  4. Test that `ifft2c(fft2c(img))` matches the image with `np.allclose`.
  5. Plot the spectrum of a clean image next to a noisy one (use the sample pair in the group
     chat) and note the extra bright spots.
- **Done when:** `src/fourier.py` and a round-trip test are merged.
- **Watch out:** Forgetting fftshift or ifftshift is the most common bug. Take the real part at the end.

### Role 5: Ideal Notch Filter Developer | Kelvin

- **Goal:** A mask that blocks small circles around chosen spots in the spectrum, and the symmetric
  spot on the other side.
- **Approach:**
  1. Start with a mask of ones the same shape as the image.
  2. For each centre (row, col) the partner is (2\*cy - row, 2\*cx - col) with cy = H//2 and
     cx = W//2. Noise spots always come in these pairs.
  3. Build a distance grid with `np.hypot` and set the mask to 0 wherever the distance to a centre
     or its partner is at most the radius.
  4. Test: for one centre, check by hand that both the centre and the partner are 0, and a
     far-away point is 1.
- **Done when:** `ideal_notch_mask` is merged in the Ideal section of `src/filters.py` with a test.
- **Watch out:** A radius that is too big removes real image detail. Never zero the very middle
  (the DC point), which carries the image brightness.

### Role 6: Butterworth and Gaussian Filter Developer | Asante

- **Goal:** Smooth versions of the notch mask, which usually leave fewer ripples in the cleaned
  image than the ideal one.
- **Approach:**
  1. Use the same inputs as Kelvin's function: shape, centres and a radius or sigma. Handle each
     centre and its symmetric partner the same way.
  2. Butterworth, for each spot: `1 / (1 + (radius / D) ** (2 * order))`, where D is the distance
     to the spot. Multiply all the spots together.
  3. Gaussian, for each spot: `1 - np.exp(-D**2 / (2 * sigma**2))`. Multiply them together.
  4. Check the mask is close to 0 at the spots and close to 1 far away, and its values stay
     between 0 and 1.
- **Done when:** Both masks are merged in the Butterworth and Gaussian section of `src/filters.py` with tests.
- **Watch out:** Avoid dividing by zero where D = 0, for example `D = np.maximum(D, 1e-6)`. Keep
  your code in your own section of filters.py.

### Role 7: Auto Peak Detection Developer | Lambert

- **Goal:** A function that finds the noise spots in the spectrum automatically.
- **Approach:**
  1. Input is the log spectrum from Samuel's function. Set a small circle around the centre
     (about 10 to 15 pixels) to zero first so the DC peak is ignored.
  2. Find bright local maxima, for example with
     `skimage.feature.peak_local_max(spec, min_distance=10, threshold_rel=0.5)`.
  3. Return a list of (row, col) points.
  4. Test on the sample noisy image. The peaks should match the stripe frequencies that Henry used.
- **Done when:** `find_peaks` is merged in `src/detect.py` and finds the expected peaks on the sample.
- **Watch out:** A low threshold picks up real image detail. Peaks come in symmetric pairs, so
  document whether you return both or one of each.

### Role 8: Evaluation Engineer | Dzah

- **Goal:** Functions that score a cleaned image and time a method.
- **Approach:**
  1. `psnr = skimage.metrics.peak_signal_noise_ratio(clean, test, data_range=255)`
  2. `ssim = skimage.metrics.structural_similarity(clean, test, data_range=255)`
  3. `timed(fn, *args)` returns the result and the seconds taken, using `time.perf_counter()`.
  4. Test with the sample pair: clean against clean gives SSIM 1, and the sample noisy image gives
     about 18 dB PSNR and 0.25 SSIM.
- **Done when:** `src/metrics.py` and a test are merged.
- **Watch out:** Both images must be the same shape and in 0-255. PSNR of identical images is
  infinite, so handle that case.

### Role 9: Experiment and Comparison Analyst | Sasu

- **Goal:** Make sure the whole team can run the code, and plan the experiments we will run later.
- **Approach:**
  1. Make sure everyone can install the libraries with `pip install -r requirements.txt` and open
     a notebook. Help anyone who is stuck.
  2. Choose 5 test images with variety and 2 noise settings (for example one stripe, then three
     stripes at different angles).
  3. Write them in `docs/experiments.md` with what you will compare: ideal vs Butterworth vs
     Gaussian, manual vs automatic detection.
  4. Review the pull request of Role 8 and keep an eye on the others.
- **Done when:** `docs/experiments.md` is merged and no one is blocked by their setup.
- **Watch out:** Do not wait for the code to exist. Plan from the interfaces and the sample images.

### Role 10: Report and Documentation Lead | James

- **Goal:** The report skeleton and the first section.
- **Approach:**
  1. Create `report/outline.md` with headings: Introduction, Background, Methodology,
     Experimental setup, Results, Discussion, Limitations, Conclusion.
  2. Write the Introduction and Problem Statement (about one page): what periodic noise is, why it
     needs removing, and what we build.
  3. Check the README quickstart works for someone new and fix anything unclear.
  4. Keep a list of sources in `report/references.md` as you read.
- **Done when:** `report/outline.md` and `report/01_introduction.md` are merged.
- **Watch out:** Write in your own words and keep track of every source you use. Others will add figures later.

### Role 11: Presentation and Demo Lead | Thomas

- **Goal:** A slide template with the story, and a first demo that shows an image and its spectrum.
- **Approach:**
  1. Agree the story in `slides/outline.md`: problem, method, results, conclusion.
  2. Choose a demo tool: Streamlit (run with `streamlit run demo/app.py`) or notebook widgets.
  3. Make the first version load an image and show it next to its spectrum. Use the sample images
     until the real functions exist.
  4. Keep the demo in `demo/` and import from `src/` when the functions are ready.
- **Done when:** `slides/outline.md` and the first demo version are merged.
- **Watch out:** Do not wait for others. Use placeholders now and swap in real functions later.

## When Sprint 1 is done

By Tuesday every issue should be merged, so Sprint 2 can combine the pieces. If your part is not
finished, say so on your issue as early as you can. A working function that runs on one image is
enough for Sprint 1. Polishing comes in Sprint 3.
