# Sprint 3: Fresh-clone check and manual vs automatic comparison (v1)

**Owner:** Role 9, Experiment and Comparison Analyst (Somuah Kofi Sasu, @KofiSasu)
**Issue:** #173, [S3] R9, Sprint 3: Working pipeline end to end (due 18 Dec 2026)
**Reviewer:** Role 10, Report and Documentation Lead (@OkyereJames)

## Summary

- **The notebook does not run from a fresh clone as opened.** Jupyter and VS Code start it in `notebooks/`,
  where the first code cell fails with `ModuleNotFoundError: No module named 'src'` (#181). Run from the repo
  root, all cells pass. The N2 noise it makes does not match the agreed noise (#182).
- **`auto_notch` v1 is not usable yet.** On 110 image/noise cases it is worse than manual in all 110, and
  worse than not filtering at all in 39 (35 %). On average it is only 1.9 dB better than the noisy image
  (24.94 vs 23.06 dB), against 38.45 dB for manual. The cause is #158, which is still open.
- **The fix proposed in #158 works.** With the linear magnitude spectrum, the same detector matches manual in
  108 of 110 cases. The two misses are images with their own repeating pattern (#159).
- The pipeline uses four different ideal notch radii (2, 3, 5 and 8 px), which changes manual results by up to
  4.4 dB on the dev images (#183).
- `pytest`: 69 tests pass (64 on `main` plus 5 new ones for this comparison).

## 1. Fresh-clone run

Steps, as a new team member would follow them:

```bash
git clone <repo URL> fresh && cd fresh
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
python -m pytest -q
# then open notebooks/pipeline.ipynb in VS Code and run Restart & Run All
```

| Step | Result |
|------|--------|
| `pip install -r requirements.txt` | OK |
| `python -m pytest -q` | 64 passed |
| Notebook opened from `notebooks/` (default for Jupyter and VS Code) | **Fails in the first code cell:** `ModuleNotFoundError: No module named 'src'` (#181) |
| Notebook run from the repo root | All cells run, 10 rows of results and both figures |
| Notebook as committed | Contains the same error output, so it was not re-run before committing (README rule 6) |

For N1 the notebook's noisy images are identical to the agreed ones. For N2 they differ from the agreed ones in 7.6 to 8.7 % of pixels, by up to 25 grey levels, because `add_stripes` clips and rounds after
the first of the two stripe patterns (#182). The effect on PSNR is small (0.02 to 0.03 dB), but it means the
notebook is not testing the agreed noisy images.

## 2. Manual vs automatic comparison

### Setup

| Item | Value |
|------|-------|
| Images | T1 to T5 (dev set) and all 50 images in `data/clean/`: 55 images, 110 image/noise cases |
| Noise | N1 and N2, seed 407, from `src.batch_eval._make_noisy` (the agreed noise) |
| Manual | Ideal notch at the true spike centres |
| `auto_notch` | Role 7's `src.detect.auto_notch(img)` exactly as on `main`, with its defaults (log spectrum, `threshold_rel=0.6`, `notch_radius=5`) |
| `auto_mag` | The same detector and notch, given the linear magnitude `abs(F)` instead (the fix proposed in #158) |
| Radius | 5 px for all three (the `auto_notch` default), so only the notch positions differ |
| Metrics | PSNR and SSIM from `src.metrics`; time = median of 3 runs |

Reproduce with `python -m src.compare_v1` (about 90 seconds). Full rows: `results/v1_comparison.csv`;
detection per case: `results/v1_detection.csv`.

### Results

Mean PSNR (dB) / SSIM. Higher is better.

| Images | Cases | Noisy | Manual | `auto_notch` v1 | `auto_mag` |
|--------|:---:|:---:|:---:|:---:|:---:|
| Dev (T1 to T5) | 10 | 22.73 / 0.483 | **39.54 / 0.948** | 25.58 / 0.815 | 38.48 / 0.942 |
| `data/clean/` (50 images) | 100 | 23.09 / 0.419 | **38.34 / 0.914** | 24.88 / 0.799 | 38.26 / 0.913 |
| **All** | 110 | 23.06 / 0.425 | **38.45 / 0.917** | 24.94 / 0.800 | 38.28 / 0.916 |

| | `auto_notch` v1 | `auto_mag` |
|---|:---:|:---:|
| Same result as manual | 0 of 110 | **108 of 110** |
| Worse than the noisy image | **39 of 110** | 2 of 110 |
| True spike pairs found | 165 of 165 | 165 of 165 |
| False spike pairs | **11,577** (9 to 271 per case) | 2 |
| Median time per image | 0.145 s (about 12x manual) | 0.021 s (1.6x manual) |

![Automatic vs manual PSNR](../report/figures/v1_scatter.png)

*Figure 1. Each point is one image and noise setting. `auto_mag` (blue) sits on the diagonal, meaning it equals
manual. `auto_notch` v1 (orange) is far below it.*

![T1 under N1](../report/figures/v1_T1_N1.png)

*Figure 2. T1 camera, N1. `auto_notch` v1 removes the stripes but also hundreds of real image frequencies,
which blurs and blotches the picture (22.7 dB, below the noisy 25.2 dB).*

### Where `auto_mag` still fails

| Image | Noise | Manual | `auto_mag` | Noisy | Extra peak |
|-------|-------|:---:|:---:|:---:|---|
| T2 page | N1 | 32.81 | 22.17 | 25.13 | (245, 256): the text-line spacing |
| clean_027 (food photo) | N1 | 28.95 | 20.93 | 26.85 | (256, 242): a repeating pattern in the photo |

Both extra peaks are present in the clean images, so they are image content, not noise. This is #159 again,
now also on a real photo. The two images with text in `data/clean/` (clean_036 handwriting, clean_048 printed
pages) were handled correctly. clean_024 ("Box Documents Papers" in `data/SOURCES.md`) is a photo of a box,
not a document.

## 3. Bugs

### Sprint 2 bugs, re-tested on `main`

The Sprint 2 bugs are #158 to #162. `results/week6_comparison.md` listed them as #150 to #154 by mistake; that
table is corrected in this PR.

| Issue | Bug | Status on `main` | Action |
|-------|-----|------------------|--------|
| #158 | Log-spectrum threshold gives hundreds of false peaks | **Still open, and now in `auto_notch` v1.** `docs/interfaces.md` also says to pass `log_spectrum(img)` | Commented with the v1 numbers |
| #159 | Real periodic content removed | Still open; also seen on clean_027 | Commented |
| #160 | Edge spikes missed | **Fixed** (`exclude_border=False`) | Commented: verified, can be closed |
| #161 | Centres truncated instead of rounded | Still open | Commented: still present |
| #162 | Interfaces / fourier missing | **Fixed** (`docs/interfaces.md`, `src/fourier.py`) | Commented: verified, can be closed |

### New bugs

| # | Title | Owner | Severity |
|---|-------|-------|----------|
| #181 | Notebook fails from a fresh clone (`No module named 'src'`) and is committed with that error | Role 1 | High |
| #182 | Notebook N2 noise does not match the agreed noise: `add_stripes` clips by default, unlike `docs/interfaces.md` | Roles 3, 1 | Medium |
| #183 | Ideal notch radius differs across the pipeline (2, 3, 5, 8 px) | Roles 5, 7, 1 | Medium |

## 4. Recommendations

1. **Role 7:** switch `auto_notch` to the linear magnitude (`np.abs(shifted)`) before the final results. That
   one-line change takes it from 24.94 to 38.28 dB mean PSNR here. Then update `docs/interfaces.md`.
2. **Role 1:** make the notebook work from `notebooks/` (#181), add an automatic-detection section so the
   pipeline is end to end, and re-run it before committing.
3. **Roles 5 and 7:** agree one ideal radius and use it in `batch_eval`, `auto_notch`, the notebook and the demo
   (#183). On the dev images, r = 2 gives 43.95 dB, r = 3 gives 42.32 dB and r = 5 gives 39.54 dB.
4. **Role 3:** when generating `data/noisy/`, add multi-component noise with `clip=False` and clip once at the end
   (#182), so the files match `docs/experiments.md`.
