### N1

| Method | Detection | Params | PSNR (dB) | SSIM | Time (s) | Gain (dB) | Worse than noisy |
|---|---|---|---:|---:|---:|---:|---:|
| noisy | none | - | 25.57 | 0.511 | 0.0000 | +0.00 | 0/20 |
| ideal | manual | r=3 | 42.70 | 0.934 | 0.0771 | +17.13 | 0/20 |
| butterworth | manual | r=5;n=2 | 41.36 | 0.934 | 0.1125 | +15.78 | 0/20 |
| gaussian | manual | sigma=2 | 44.23 | 0.938 | 0.1011 | +18.66 | 0/20 |
| ideal | auto_mag | r=3 | 42.70 | 0.934 | 0.1077 | +17.13 | 0/20 |
| butterworth | auto_mag | r=5;n=2 | 41.36 | 0.934 | 0.1414 | +15.78 | 0/20 |
| gaussian | auto_mag | sigma=2 | 44.23 | 0.938 | 0.1304 | +18.66 | 0/20 |
| ideal | auto_log | r=3 | 28.48 | 0.845 | 1.2177 | +2.90 | 4/20 |

### N2

| Method | Detection | Params | PSNR (dB) | SSIM | Time (s) | Gain (dB) | Worse than noisy |
|---|---|---|---:|---:|---:|---:|---:|
| noisy | none | - | 20.92 | 0.260 | 0.0000 | +0.00 | 0/20 |
| ideal | manual | r=3 | 36.25 | 0.837 | 0.0948 | +15.32 | 0/20 |
| butterworth | manual | r=5;n=2 | 36.04 | 0.840 | 0.1662 | +15.12 | 0/20 |
| gaussian | manual | sigma=2 | 36.53 | 0.841 | 0.1373 | +15.60 | 0/20 |
| ideal | auto_mag | r=3 | 36.25 | 0.837 | 0.1202 | +15.32 | 0/20 |
| butterworth | auto_mag | r=5;n=2 | 36.04 | 0.840 | 0.1935 | +15.12 | 0/20 |
| gaussian | auto_mag | sigma=2 | 36.53 | 0.841 | 0.1722 | +15.60 | 0/20 |
| ideal | auto_log | r=3 | 27.73 | 0.812 | 1.2743 | +6.80 | 0/20 |
