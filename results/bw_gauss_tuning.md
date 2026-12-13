# Sprint 2 Role 6: Butterworth and Gaussian tuning

Run from the repository root:

```bash
python -m src.bw_gauss_tuning --repeats 3
```

The experiment uses the shared development images T1--T5, noise settings N1 and N2,
seed 407, and the manual spike coordinates defined by `docs/experiments.md`. The
Butterworth radius is held at 5 pixels while order is swept over 1, 2, 3 and 4.
Gaussian sigma is swept over 2, 3, 4, 5, 6 and 8 pixels. Each method is timed over
three runs (median reported). Restored images are clipped to [0, 255] before PSNR
and SSIM are calculated, consistent with the shared experiment plan.

## Selected settings

| Filter | Candidate settings | Selected setting | Mean PSNR |
|---|---|---|---:|
| Butterworth | radius 5; orders 1, 2, 3, 4 | radius 5; order 2 | 40.32 dB |
| Gaussian | sigma 2, 3, 4, 5, 6, 8 | sigma 2 | 44.16 dB |

Selection maximizes mean PSNR over the ten T1--T5 / N1--N2 combinations. The CSV
contains the baseline and every candidate configuration, including per-image PSNR,
SSIM, timing and parameter values; these means can therefore be reproduced from
`bw_gauss_tuning.csv`.
