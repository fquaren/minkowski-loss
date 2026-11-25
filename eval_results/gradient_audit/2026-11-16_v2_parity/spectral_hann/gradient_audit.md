# Gradient audit

## Gradients at `vanilla_v4` (best, epoch 24), 512 x 128 patches, anneal 0.1

MSE: value 9.563e-05, signal ||mu|| 3.193e-04 ± 9.1e-06, per-batch median 3.802e-04 (noise fraction 0.29)

| loss | λ used | parity λ* (± se) | share r = λ/λ* | per-batch λ* | cos | cos corr. | Adam share | noise frac | clip engaged |
|---|---|---|---|---|---|---|---|---|---|
| spectral | 5.0e-04 | 2.09e-01 (± 7.5e-03) | 0.00239 | 2.20e-01 | +0.281 | +0.282 | 0.00524 | 0.23 | 0% |

