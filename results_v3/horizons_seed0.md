# Horizon evaluation (test split, 184 forecasts, data tier: tier1_era5_weatherbench, seed 0)

Recursive latent rollout of the frozen upstream; leads beyond 30 days extrapolate past the training horizon.

| Model | RMSE 1 d (K) | RMSE 7 d (K) | RMSE 30 d (K) | RMSE 90 d (K) | ACC 1 d | ACC 7 d | ACC 30 d | ACC 90 d |
|---|---|---|---|---|---|---|---|---|
| Climatology | 2.28 | 2.28 | 2.30 | 2.32 | 0.000 | 0.000 | 0.000 | 0.000 |
| Persistence | 1.43 | 2.80 | 3.00 | 3.12 | 0.798 | 0.243 | 0.140 | 0.087 |
| PINT-JEPA rollout + lightweight decoder | 1.52 | 2.14 | 2.25 | 2.33 | 0.754 | 0.349 | 0.241 | 0.159 |
| PINT-JEPA rollout + matched D0 (leads <= 30) | 1.31 | 2.13 | 2.25 | – | 0.815 | 0.363 | 0.246 | – |

Seasonal branch RMSE against the harmonic reference S_ref (K): 1 d: 0.20, 7 d: 0.17, 30 d: 0.16, 90 d: 0.38
