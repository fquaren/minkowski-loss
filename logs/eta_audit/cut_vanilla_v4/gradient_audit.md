# Gradient audit

## Gradients at `vanilla_v4` (best, epoch 24), 512 x 128 patches, anneal 0.1

MSE: value 8.396e-05, signal ||mu|| 3.328e-04 ± 7.7e-06, per-batch median 3.642e-04 (noise fraction 0.16)

| loss | λ used | parity λ* (± se) | share r = λ/λ* | per-batch λ* | cos | cos corr. | Adam share | noise frac | clip engaged |
|---|---|---|---|---|---|---|---|---|---|
| eta | 1.0e+00 | 9.90e-07 (± 2.3e-08) | 1.01e+06 | 1.00e-06 | +0.196 | +0.196 | 2.79e+06 | 0.08 | 100% |

