# Gradient audit

## Gradients at `vanilla_v4` (best, epoch 24), 512 x 128 patches, anneal 0.1

MSE: value 9.563e-05, signal ||mu|| 3.193e-04 ± 9.1e-06, per-batch median 3.802e-04 (noise fraction 0.29)

| loss | λ used | parity λ* (± se) | share r = λ/λ* | per-batch λ* | cos | cos corr. | Adam share | noise frac | clip engaged |
|---|---|---|---|---|---|---|---|---|---|
| wmse | 1.0e+00 | 1.33e-04 (± 5.7e-06) | 7.54e+03 | 1.64e-04 | +0.037 | +0.037 | 1.22e+04 | -0.04 | 86% |
| quantile | 1.0e+00 | 4.22e-03 (± 1.1e-04) | 237 | 4.98e-03 | -0.129 | -0.129 | 78.1 | 0.01 | 0% |
| fss | 1.0e+00 | 7.61e-05 (± 3.1e-06) | 1.31e+04 | 8.17e-05 | +0.090 | +0.090 | 2.47e+04 | 0.21 | 99% |

