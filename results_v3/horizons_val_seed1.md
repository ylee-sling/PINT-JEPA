# Horizon evaluation (validation split, 131 forecasts, data tier: tier1_era5_weatherbench, seed 1)

Recursive latent rollout of the frozen upstream; leads beyond 30 days extrapolate past the training horizon.

| Model | RMSE 1 d (K) | RMSE 7 d (K) | RMSE 30 d (K) | RMSE 90 d (K) | ACC 1 d | ACC 7 d | ACC 30 d | ACC 90 d |
|---|---|---|---|---|---|---|---|---|
| Climatology | 2.29 | 2.28 | 2.29 | 2.29 | 0.000 | 0.000 | 0.000 | 0.000 |
| Persistence | 1.43 | 2.79 | 3.03 | 3.08 | 0.796 | 0.243 | 0.118 | 0.089 |
| PINT-JEPA rollout + lightweight decoder | 1.54 | 2.14 | 2.24 | 2.33 | 0.748 | 0.335 | 0.200 | 0.047 |
| PINT-JEPA rollout + matched D0 (leads <= 30) | 1.30 | 2.11 | 2.23 | – | 0.816 | 0.370 | 0.238 | – |

Seasonal branch RMSE against the harmonic reference S_ref (K): 1 d: 0.21, 7 d: 0.21, 30 d: 0.22, 90 d: 0.34
