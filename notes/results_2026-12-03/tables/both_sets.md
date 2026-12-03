## Random set (4,096 patches): all data -> extremes withheld

| model | seeds (all / withheld) | MAE | CRPS | extreme-hour frequency, model / obs | extreme-pixel volume, model / obs |
|---|---|---|---|---|---|
| U-Net, MSE | 3 / 3 | 0.0435 → 0.0437 | 0.0435 → 0.0437 | 0.04 → 0.02 | 0.03 → 0.01 |
| U-Net, MSE + quantile mapping | 1 / 1 | 0.0467 → 0.0480 | 0.0467 → 0.0480 | 0.39 → 0.16 | 0.76 → 0.37 |
| U-Net, quantile loss | 1 / 1 | 0.0490 → 0.0495 | 0.0490 → 0.0495 | 0.05 → 0.03 | 0.02 → 0.03 |
| U-Net, weighted MSE | 1 / 1 | 0.0464 → 0.0488 | 0.0464 → 0.0488 | 0.18 → 0.03 | 0.12 → 0.00 |
| U-Net, FSS loss | 1 / 1 | 0.0453 → 0.0455 | 0.0453 → 0.0455 | 1.11 → 1.32 | 0.67 → 0.49 |
| U-Net, Minkowski area only | 1 / 1 | 0.0446 → 0.0452 | 0.0446 → 0.0452 | 0.32 → 0.34 | 0.10 → 0.13 |
| U-Net, Minkowski | 3 / 3 | 0.0458 → 0.0458 | 0.0458 → 0.0458 | 0.60 → 0.59 | 0.15 → 0.15 |
| U-Net, eta (tail fit to a GPD; withheld: shape capped at 0.2) | 1 / 1 | 0.0437 → 0.0437 | 0.0437 → 0.0437 | 1.26 → 1.08 | 0.46 → 0.38 |
| U-Net, eta oracle (withheld only) | 0 / 1 | – → 0.0437 | – → 0.0437 | – → 1.26 | – → 0.49 |
| FM, no reward (control) | 3 / 3 | 0.0553 → 0.0550 | 0.0324 → 0.0325 | 0.47 → 0.17 | 0.29 → 0.07 |
| FM, no reward + quantile mapping | 1 / 1 | 0.0564 → 0.0563 | 0.0324 → 0.0325 | 1.14 → 0.53 | 1.01 → 0.39 |
| FM, pixel CRPS reward | 1 / 1 | 0.0546 → 0.0561 | 0.0320 → 0.0320 | 0.42 → 0.28 | 0.27 → 0.12 |
| FM, FSS reward (gamed) | 1 / 1 | 0.0576 → 0.0561 | 0.0323 → 0.0321 | 4.89 → 3.15 | 1.53 → 0.76 |
| FM, area-only reward (gamed) | 1 / 1 | 0.0585 → 0.0577 | 0.0323 → 0.0319 | 1.24 → 1.10 | 0.76 → 0.48 |
| FM, Minkowski reward | 3 / 3 | 0.0577 → 0.0566 | 0.0322 → 0.0323 | 1.43 → 0.99 | 0.78 → 0.40 |
| FM, threshold-weighted pixel CRPS | 1 / 2 | 0.0582 → 0.0588 | 0.0315 → 0.0315 | 1.34 → 0.83 | 0.74 → 0.46 |

## Extremes set (1,024 patches, 187 above 50.1 mm/h): all data -> extremes withheld

| model | exceedance ratio | hit rate | false-alarm ratio | spatial skill (FSS) | tail CRPS | kept when withheld (exceedance) |
|---|---|---|---|---|---|---|
| U-Net, MSE | 0.026 → 0.013 | 0.02 → 0.01 | 0.00 → 0.00 | 0.05 → 0.03 | 17.3 → 17.1 | 49% |
| U-Net, MSE + quantile mapping | 1.066 → 0.823 | 0.24 → 0.16 | 0.17 → 0.09 | 0.44 → 0.48 | 28.4 → 24.1 | 77% |
| U-Net, quantile loss | 0.085 → 0.040 | 0.04 → 0.02 | 0.11 → 0.25 | 0.21 → 0.13 | 17.9 → 17.3 | 47% |
| U-Net, weighted MSE | 0.116 → 0.008 | 0.08 → 0.02 | 0.12 → 0.00 | 0.22 → 0.02 | 17.1 → 17.0 | 7% |
| U-Net, FSS loss | 0.437 → 0.338 | 0.48 → 0.56 | 0.34 → 0.42 | 0.60 → 0.55 | 20.9 → 20.3 | 77% |
| U-Net, Minkowski area only | 0.165 → 0.175 | 0.19 → 0.21 | 0.03 → 0.07 | 0.41 → 0.42 | 17.6 → 18.3 | 106% |
| U-Net, Minkowski | 0.139 → 0.132 | 0.33 → 0.29 | 0.15 → 0.14 | 0.31 → 0.30 | 18.1 → 18.3 | 95% |
| U-Net, eta (tail fit to a GPD; withheld: shape capped at 0.2) | 0.226 → 0.176 | 0.42 → 0.42 | 0.56 → 0.40 | 0.34 → 0.23 | 23.2 → 19.9 | 78% |
| U-Net, eta oracle (withheld only) | – → 0.288 | – → 0.49 | – → 0.51 | – → 0.36 | – → 24.4 | – |
| FM, no reward (control) | 0.242 → 0.129 | 0.24 → 0.11 | 0.25 → 0.16 | 0.42 → 0.32 | 16.5 → 16.7 | 53% |
| FM, no reward + quantile mapping | 0.905 → 0.482 | 0.47 → 0.26 | 0.37 → 0.28 | 0.58 → 0.56 | 17.4 → 16.7 | 53% |
| FM, pixel CRPS reward | 0.229 → 0.173 | 0.23 → 0.15 | 0.23 → 0.22 | 0.40 → 0.38 | 16.5 → 16.6 | 76% |
| FM, FSS reward (gamed) | 0.607 → 0.335 | 0.58 → 0.42 | 0.63 → 0.62 | 0.52 → 0.44 | 16.4 → 16.4 | 55% |
| FM, area-only reward (gamed) | 0.501 → 0.364 | 0.41 → 0.35 | 0.47 → 0.45 | 0.54 → 0.49 | 16.3 → 16.4 | 73% |
| FM, Minkowski reward | 0.479 → 0.303 | 0.47 → 0.32 | 0.47 → 0.44 | 0.51 → 0.46 | 16.3 → 16.4 | 63% |
| FM, threshold-weighted pixel CRPS | 0.479 → 0.366 | 0.45 → 0.33 | 0.43 → 0.39 | 0.52 → 0.48 | 16.3 → 16.3 | 76% |
