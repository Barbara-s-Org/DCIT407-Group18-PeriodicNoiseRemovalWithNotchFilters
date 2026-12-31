# Week 6: Manual vs automatic notch centres

**Owner:** Role 9, Experiment and Comparison Analyst (Somuah Kofi Sasu, @KofiSasu)
**Issue:** #148, [S2] R9, Sprint 2: Core methods working (due Fri 4 Dec 2026)
**Reviewer:** Role 10, Report and Documentation Lead (@OkyereJames)

## Summary

Tested on the 5 development images (T1 to T5) **and the 20 real photos in `data/clean/`**, under both noise
settings: 50 image/noise cases in total.

- **The automatic detector finds every true noise spike** in all 50 cases (75 of 75 spike pairs).
- **With the input its docstring recommends (log spectrum), it also finds 9 to 235 false spike pairs per case**
  (4,610 in total). Notching them all makes automatic about **11 to 13 dB worse than manual** on average, and in
  5 cases worse than not filtering at all.
- **With the linear magnitude spectrum as input, automatic gives exactly the same result as manual in 49 of
  50 cases**, including all 40 real-photo cases. The exception is T2 page under N1, where the detector also
  removes the real text-line frequency of the document.
- Automatic costs about 1.6 to 1.8x the time of manual when detection works, and up to about 33x when it
  returns hundreds of peaks.
- **On the real photos, clipping limits every method.** 9 of the 20 photos are dark or bright enough that more
  than 10 % of pixels clip when the noise is added. There, even manual reaches only 32.9 dB on average,
  against 43.4 dB for the others.
- Five bugs are logged as GitHub issues (see [Bugs logged](#bugs-logged)). B1 and B2 must be fixed before
  automatic detection can be used in the final results.

## 1. Setup

Everything follows `docs/experiments.md`, so the numbers can be joined with `results/first_batch.csv`.

| Item | Value |
|------|-------|
| Development images | T1 camera, T2 page, T3 moon, T4 brick, T5 grass (512 x 512, `uint8`), from `docs/experiments.md`, section 1 |
| Real images | `clean_001` to `clean_020` in `data/clean/` (512 x 512 grayscale `uint8`, sources in `data/SOURCES.md`) |
| Noise | N1 (40, 0, 20) and N2 (48, 48, 25) + (0, 64, 25), seed 407, from `src.batch_eval._make_noisy` |
| Filter | Ideal notch, radius 3 (`src.filters.ideal_notch_mask`), the same for every method |
| Manual | Notch centres = true spike positions from `docs/experiments.md`, section 2 (`src.batch_eval.ideal_manual`) |
| `auto_log` | Centres from `src.detect.find_peaks` on `log(1 + abs(F))`, default settings (`dc_radius=10`, `min_distance=10`, `threshold_rel=0.6`) |
| `auto_mag` | Same, but on the linear magnitude `abs(F)` |
| Metrics | The agreed metrics from `docs/experiments.md`, section 5: PSNR and SSIM from `src.metrics` (`data_range=255`, clipped, compared as float). Time = median of 3 runs, covering FFT + detection + mask + inverse FFT |
| Clipping | % of pixels pushed outside 0..255 by the noise (and so clipped), for the same noise and seed |

Two automatic variants are run because the detector's input is not defined anywhere yet:
`find_peaks` says its input is "typically log-scaled", but `src/fourier.py` has no spectrum function
and `docs/interfaces.md` is not in the repo (bug B5). Role 7's `auto_notch(img)` is a Sprint 2 task
that is not merged yet, so the automatic pipeline here is built from `find_peaks` directly.

**Checks:** the manual and noisy rows for T1 to T5 reproduce `results/first_batch.csv` exactly (all 20 PSNR
and SSIM values), and the clipping values for T1 to T5 match the table in `docs/experiments.md`, section 3.

To reproduce everything (results, detection table and figures):

```bash
python -m src.compare_manual_auto                 # both image sets
python -m src.compare_manual_auto --images dev    # T1-T5 only
python -m src.compare_manual_auto --images clean  # data/clean/ only
```

## 2. Development images (T1 to T5)

### 2.1 Restoration quality

PSNR (dB) / SSIM against the clean image. Higher is better. **Bold** = worse than the noisy image.

| Image | Noise | Noisy (baseline) | Manual | `auto_log` | `auto_mag` |
|-------|-------|------------------|--------|------------|------------|
| T1 camera | N1 | 25.24 / 0.557 | 39.67 / 0.968 | 26.70 / 0.836 | 39.67 / 0.968 |
| T1 camera | N2 | 20.55 / 0.297 | 36.07 / 0.915 | 26.47 / 0.819 | 36.07 / 0.915 |
| T2 page   | N1 | 25.13 / 0.569 | 39.05 / 0.962 | **22.67** / 0.766 | **24.42** / 0.897 |
| T2 page   | N2 | 20.31 / 0.337 | 36.73 / 0.925 | 22.52 / 0.747 | 36.73 / 0.925 |
| T3 moon   | N1 | 25.14 / 0.395 | 52.41 / 0.997 | 39.81 / 0.988 | 52.41 / 0.997 |
| T3 moon   | N2 | 20.20 / 0.130 | 48.75 / 0.997 | 39.55 / 0.988 | 48.75 / 0.997 |
| T4 brick  | N1 | 25.13 / 0.579 | 35.01 / 0.920 | 26.57 / 0.838 | 35.01 / 0.920 |
| T4 brick  | N2 | 20.19 / 0.340 | 48.36 / 0.991 | 27.24 / 0.871 | 48.36 / 0.991 |
| T5 grass  | N1 | 25.14 / 0.910 | 44.13 / 0.999 | 28.31 / 0.953 | 44.13 / 0.999 |
| T5 grass  | N2 | 20.22 / 0.716 | 43.06 / 0.998 | 28.48 / 0.956 | 43.06 / 0.998 |
| **Mean** | | 22.73 / 0.483 | **42.32 / 0.967** | 28.83 / 0.876 | 40.86 / 0.961 |

### 2.2 Detection accuracy

A spike and its symmetric partner count as one pair. A true spike is "found" if a detected peak is
within 1 pixel of it.

| Image | Noise | True pairs | `auto_log` found / false pairs | `auto_mag` found / false pairs |
|-------|-------|:---:|:---:|:---:|
| T1 camera | N1 | 1 | 1 / 182 | 1 / 0 |
| T1 camera | N2 | 2 | 2 / 170 | 2 / 0 |
| T2 page   | N1 | 1 | 1 / 39  | 1 / **1** (row 245, col 256) |
| T2 page   | N2 | 2 | 2 / 56  | 2 / 0 |
| T3 moon   | N1 | 1 | 1 / 21  | 1 / 0 |
| T3 moon   | N2 | 2 | 2 / 21  | 2 / 0 |
| T4 brick  | N1 | 1 | 1 / 21  | 1 / 0 |
| T4 brick  | N2 | 2 | 2 / 21  | 2 / 0 |
| T5 grass  | N1 | 1 | 1 / 235 | 1 / 0 |
| T5 grass  | N2 | 2 | 2 / 231 | 2 / 0 |
| **Total** | | 15 | **15 / 997** | **15 / 1** |

![Detected peaks on T1 / N1](../report/figures/week6_spectra.png)

*Figure 1. T1 camera, N1. Left: on the log spectrum, `threshold_rel=0.6` lets 366 peaks through (red).
Right: on the linear magnitude, only the 2 true spikes (green) are found.*

Why: `threshold_rel` keeps peaks above 0.6 x the highest value. A log spectrum squeezes the range, so
ordinary image texture is already above 60 % of the maximum. On the linear spectrum the noise spikes are
far stronger than the texture, so 0.6 separates them cleanly.

### 2.3 The T2 page failure

![T2 page, N1](../report/figures/week6_T2_N1.png)

*Figure 2. T2 page, N1, centre crop. The automatic filter removes the stripes but adds horizontal banding.*

The page has real periodic structure: its text lines repeat about every 46 pixels, which puts a peak
11 pixels above and below the centre of the spectrum (row 245/267, col 256). That peak is already there
in the clean page. It sits just outside the DC exclusion radius of 10. Under N1 it reaches 77 % of the noise spike
(threshold 60 %), so the detector treats it as noise and notches it. Under N2 the noise is stronger, so the
text-line peak is only 56 % of the maximum and is kept.

This matters for the project because scanned documents are our target use case (`docs/experiments.md`,
T2). A detector that only uses "brightest peaks" will remove line spacing from any page with regular lines.

## 3. Real images (`data/clean/`)

### 3.1 Restoration quality

PSNR (dB) / SSIM. `auto_mag` is left out of the table because it is **identical to manual in all 40 rows**
(same centres, so same PSNR and SSIM). **Bold** = worse than the noisy image.

| Image | Noise | Clipped % | Noisy (baseline) | Manual (= `auto_mag`) | `auto_log` | `auto_log` false pairs |
|-------|-------|---:|------------------|--------|------------|---:|
| clean_001 | N1 | 14.9 | 25.83 / 0.464 | 36.53 / 0.894 | 28.42 / 0.812 | 61 |
| clean_001 | N2 | 19.2 | 21.34 / 0.204 | 31.29 / 0.732 | 27.57 / 0.772 | 72 |
| clean_002 | N1 | 10.0 | 25.51 / 0.674 | 40.26 / 0.967 | 29.33 / 0.867 | 185 |
| clean_002 | N2 | 15.6 | 21.13 / 0.462 | 31.97 / 0.839 | 28.38 / 0.834 | 175 |
| clean_003 | N1 | 32.9 | 26.88 / 0.673 | 31.93 / 0.712 | **24.95** / 0.635 | 196 |
| clean_003 | N2 | 34.2 | 22.18 / 0.497 | 27.04 / 0.594 | 23.61 / 0.586 | 197 |
| clean_004 | N1 | 4.6 | 25.26 / 0.526 | 46.77 / 0.990 | 28.68 / 0.897 | 70 |
| clean_004 | N2 | 12.9 | 20.94 / 0.268 | 33.98 / 0.848 | 28.03 / 0.854 | 75 |
| clean_005 | N1 | 44.3 | 27.83 / 0.442 | 32.32 / 0.554 | 30.04 / 0.564 | 175 |
| clean_005 | N2 | 43.9 | 23.00 / 0.181 | 26.85 / 0.307 | 27.31 / 0.427 | 188 |
| clean_006 | N1 | 1.0 | 25.16 / 0.552 | 44.08 / 0.993 | 27.97 / 0.889 | 146 |
| clean_006 | N2 | 6.3 | 20.50 / 0.276 | 37.75 / 0.944 | 27.74 / 0.869 | 135 |
| clean_007 | N1 | 0.3 | 25.14 / 0.512 | 51.87 / 0.997 | 28.69 / 0.926 | 36 |
| clean_007 | N2 | 1.6 | 20.27 / 0.212 | 41.68 / 0.970 | 28.53 / 0.911 | 39 |
| clean_008 | N1 | 0.2 | 25.14 / 0.775 | 47.88 / 0.998 | 29.74 / 0.942 | 193 |
| clean_008 | N2 | 5.4 | 20.46 / 0.507 | 38.38 / 0.967 | 29.12 / 0.921 | 182 |
| clean_009 | N1 | 0.1 | 25.14 / 0.394 | 44.65 / 0.982 | 29.31 / 0.923 | 49 |
| clean_009 | N2 | 0.3 | 20.21 / 0.146 | 47.63 / 0.995 | 29.46 / 0.935 | 47 |
| clean_010 | N1 | 0.1 | 25.14 / 0.391 | 48.68 / 0.992 | 35.67 / 0.967 | 33 |
| clean_010 | N2 | 0.5 | 20.22 / 0.140 | 47.43 / 0.993 | 35.31 / 0.962 | 33 |
| clean_011 | N1 | 2.2 | 25.19 / 0.542 | 43.67 / 0.987 | **24.08** / 0.831 | 59 |
| clean_011 | N2 | 10.9 | 20.80 / 0.270 | 35.03 / 0.856 | 23.95 / 0.813 | 70 |
| clean_012 | N1 | 0.0 | 25.13 / 0.568 | 49.19 / 0.996 | **22.41** / 0.841 | 66 |
| clean_012 | N2 | 1.9 | 20.27 / 0.280 | 43.54 / 0.980 | 22.39 / 0.832 | 63 |
| clean_013 | N1 | 24.1 | 26.29 / 0.401 | 37.38 / 0.886 | 28.33 / 0.813 | 9 |
| clean_013 | N2 | 25.4 | 21.84 / 0.179 | 29.83 / 0.625 | 27.02 / 0.741 | 38 |
| clean_014 | N1 | 3.0 | 25.26 / 0.438 | 42.05 / 0.977 | 30.50 / 0.910 | 81 |
| clean_014 | N2 | 4.7 | 20.43 / 0.184 | 36.94 / 0.951 | 28.14 / 0.893 | 67 |
| clean_015 | N1 | 6.3 | 25.36 / 0.456 | 41.66 / 0.968 | 27.02 / 0.836 | 56 |
| clean_015 | N2 | 9.1 | 20.73 / 0.217 | 34.02 / 0.864 | 26.48 / 0.800 | 62 |
| clean_016 | N1 | 0.6 | 25.15 / 0.480 | 48.17 / 0.994 | 29.64 / 0.901 | 83 |
| clean_016 | N2 | 2.8 | 20.30 / 0.216 | 41.63 / 0.970 | 29.45 / 0.887 | 86 |
| clean_017 | N1 | 0.1 | 25.14 / 0.512 | 48.99 / 0.995 | 31.98 / 0.942 | 83 |
| clean_017 | N2 | 3.6 | 20.34 / 0.228 | 42.76 / 0.974 | 31.81 / 0.932 | 78 |
| clean_018 | N1 | 5.2 | 25.34 / 0.444 | 40.36 / 0.952 | 28.49 / 0.837 | 56 |
| clean_018 | N2 | 7.1 | 20.59 / 0.209 | 35.67 / 0.892 | 27.54 / 0.799 | 63 |
| clean_019 | N1 | 16.0 | 25.73 / 0.447 | 40.35 / 0.951 | 28.91 / 0.845 | 38 |
| clean_019 | N2 | 23.4 | 21.74 / 0.223 | 30.83 / 0.708 | 28.01 / 0.819 | 52 |
| clean_020 | N1 | 15.3 | 25.85 / 0.536 | 37.25 / 0.899 | **25.46** / 0.726 | 115 |
| clean_020 | N2 | 17.8 | 21.20 / 0.296 | 30.71 / 0.738 | 24.85 / 0.654 | 101 |
| **Mean** | | | 23.25 / 0.386 | **39.48 / 0.886** | 28.11 / 0.829 | |

![PSNR on the 20 real images](../report/figures/week6_clean_psnr.png)

*Figure 3. PSNR on each real image. Manual and `auto_mag` sit on the same points; `auto_log` stays close to the
noisy baseline and drops below it on clean_003, 011, 012 and 020 under N1.*

### 3.2 Detection accuracy

| | True pairs | Found | False pairs (total) | False pairs per case |
|---|:---:|:---:|:---:|:---:|
| `auto_log` | 60 | 60 | 3,613 | 9 to 197 |
| `auto_mag` | 60 | 60 | **0** | 0 |

The real photos are all natural scenes, with no regular texture as strong as T2's text lines, so `auto_mag` has
no false peaks on any of them. That does **not** show that B2 is fixed: the dataset has no scanned documents yet,
and those are the images most likely to trigger it.

### 3.3 Clipping

On the dev images at most 6.7 % of pixels clip. On the real photos, 9 of the 20 images go over 10 % in at
least one setting, and clean_005 (a very dark photo, mean grey level 7) clips 44 %. Clipped pixels lose
information that no frequency filter can bring back:

| Manual result on real images | Cases | Mean PSNR | Mean SSIM |
|---|:---:|:---:|:---:|
| 10 % or less of pixels clipped | 25 | 43.43 dB | 0.972 |
| More than 10 % clipped | 15 | 32.89 dB | 0.743 |

Clipping and manual PSNR are strongly linked (correlation −0.82). This is why the real-image means
(39.48 dB) are lower than the dev means (42.32 dB), not a difference between the methods.

It also explains the one case where `auto_log` beats manual (clean_005, N2: 27.31 vs 26.85 dB). Heavy clipping
spreads some noise energy to other frequencies, and a few of `auto_log`'s extra notches happen to remove some of
it. That is luck, not a reason to prefer the log spectrum: on the other 39 real-image cases it is worse.

## 4. Time

Median per image, in seconds (one machine, so compare the ratios rather than the absolute values):

| Method | Dev (T1 to T5) | Real (`data/clean/`) |
|--------|---:|---:|
| Manual | 0.0094 (0.0086 to 0.0116) | 0.0145 (0.0102 to 0.0172) |
| `auto_mag` | 0.0172 (0.0161 to 0.0209) | 0.0230 (0.0183 to 0.0266) |
| `auto_log` | 0.0762 (0.0421 to 0.3042) | 0.1314 (0.0391 to 0.3301) |

Detection adds roughly 60 to 80 % to the cost. `auto_log` is slowest when it draws hundreds of notch circles,
because `ideal_notch_mask` builds a full-size distance array for each one.

## 5. Other observations

- **T4 brick under N1 is the weakest dev result for manual (35.01 dB).** The oracle in `docs/experiments.md`
  (a 3 x 3 block per spike) reaches 39.86 dB. A radius-3 disc covers 29 pixels instead of 9 and removes
  more of the brick's own texture near the spike. This is a tuning point for Role 5 (ideal radius), not a bug.
- **Automatic is never better than manual** (apart from the clipping side effect above). That is expected: with
  whole-number frequencies the manual centres are exactly right. Automatic will only pay off on real scans,
  where the true positions are unknown.

## 6. Recommendations

1. **Role 7:** fix B1 and B2 before `auto_notch` is used in the final grid. A quick fix for B1 is to document
   and use the linear magnitude, which matched manual in 49 of 50 cases here. B2 needs a test that a peak stands
   out from its local neighbourhood, or a larger low-frequency exclusion zone (tuned on T2).
2. **Role 1 / Role 4:** add `fft_spectrum` to `src/fourier.py` and state in `docs/interfaces.md` exactly which
   spectrum `find_peaks` expects (B5).
3. **Role 7 test:** add a test on a real image such as `data.camera()` with N1. The current test uses a
   texture-free synthetic image, which is why B1 was not caught.
4. **Role 2 (dataset):** when growing the set to 50 images, include scanned or printed documents (our target use
   case, and the case for B2), and avoid very dark or very bright photos, or record them as a separate
   "hard: clipping" group.
5. **Group decision (Role 3 / Role 9):** clipping now affects the final results more than the choice of method on
   9 of 20 photos. Either report clipped images separately, or agree a rule (for example, keep the noise amplitude
   but leave out images with more than 10 % clipped pixels) and record it in `docs/experiments.md`.
6. **Week 7:** rerun this comparison for Butterworth and Gaussian once Role 6's parameters are chosen.

## Bugs logged

| # | Title | Owner | Severity |
|---|-------|-------|----------|
| #158 | `find_peaks` default threshold returns hundreds of false peaks on a log spectrum | Role 7 | High |
| #159 | Detector removes real periodic content (T2 text lines) and finds peaks in noise-free images | Role 7 | High |
| #160 | `find_peaks` never detects spikes within 10 px of the spectrum edge | Role 7 | Low |
| #161 | `ideal_notch_mask` / `_notch_centers` truncate non-integer centres instead of rounding | Roles 5, 6 | Low |
| #162 | Detector input is undefined: `src/fourier.py` empty, `docs/interfaces.md` missing | Roles 1, 4 | Medium |

*Corrected in Sprint 3: this table first listed #150 to #154, which are other issues. The bugs are #158 to #162.
Their status on `main` in Sprint 3 is in `results/v1_comparison.md`, section 3.*
