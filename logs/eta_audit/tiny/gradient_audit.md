# Gradient audit

## Gradients at `cut_init` (latest, epoch 25), 16 x 128 patches, anneal 0.1

MSE: value 8.631e-05, signal ||mu|| 3.710e-04 ± 5.6e-05, per-batch median 3.930e-04 (noise fraction 0.11)

| loss | λ used | parity λ* (± se) | share r = λ/λ* | per-batch λ* | cos | cos corr. | Adam share | noise frac | clip engaged |
|---|---|---|---|---|---|---|---|---|---|
| eta | 1.0e+00 | 1.44e-06 (± 2.2e-07) | 6.93e+05 | 1.53e-06 | +0.623 | +0.634 | 1.27e+06 | -0.00 | 100% |

