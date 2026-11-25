# Gradient audit

## Gradients at `cut_init` (latest, epoch 25), 512 x 128 patches, anneal 0.1

MSE: value 8.398e-05, signal ||mu|| 3.254e-04 ± 7.4e-06, per-batch median 3.644e-04 (noise fraction 0.20)

| loss | λ used | parity λ* (± se) | share r = λ/λ* | per-batch λ* | cos | cos corr. | Adam share | noise frac | clip engaged |
|---|---|---|---|---|---|---|---|---|---|
| eta | 1.0e+00 | 8.86e-07 (± 2.0e-08) | 1.13e+06 | 9.69e-07 | +0.725 | +0.725 | 1.95e+06 | 0.05 | 100% |

