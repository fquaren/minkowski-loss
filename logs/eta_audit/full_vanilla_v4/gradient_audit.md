# Gradient audit

## Gradients at `vanilla_v4` (best, epoch 24), 512 x 128 patches, anneal 0.1

MSE: value 9.563e-05, signal ||mu|| 3.209e-04 ± 8.5e-06, per-batch median 3.824e-04 (noise fraction 0.30)

| loss | λ used | parity λ* (± se) | share r = λ/λ* | per-batch λ* | cos | cos corr. | Adam share | noise frac | clip engaged |
|---|---|---|---|---|---|---|---|---|---|
| eta | 1.0e+00 | 9.55e-07 (± 2.7e-08) | 1.05e+06 | 1.06e-06 | +0.139 | +0.140 | 2.61e+06 | 0.08 | 100% |

