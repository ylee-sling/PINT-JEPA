# Horizon evaluation (validation split, 131 forecasts, data tier: tier1_era5_weatherbench, seed 2)

Recursive latent rollout of the frozen upstream; leads beyond 30 days extrapolate past the training horizon.

| Model | RMSE 1 d (K) | RMSE 7 d (K) | RMSE 30 d (K) | RMSE 90 d (K) | ACC 1 d | ACC 7 d | ACC 30 d | ACC 90 d |
|---|---|---|---|---|---|---|---|---|
| Climatology | 2.29 | 2.28 | 2.29 | 2.29 | 0.000 | 0.000 | 0.000 | 0.000 |
| Persistence | 1.43 | 2.79 | 3.03 | 3.08 | 0.796 | 0.243 | 0.118 | 0.089 |
| PINT-JEPA rollout + lightweight decoder | 1.51 | 2.13 | 2.25 | 2.33 | 0.760 | 0.337 | 0.199 | 0.051 |
| PINT-JEPA rollout + matched D0 (leads <= 30) | 1.30 | 2.11 | 2.23 | – | 0.818 | 0.367 | 0.233 | – |

Seasonal branch RMSE against the harmonic reference S_ref (K): 1 d: 0.19, 7 d: 0.17, 30 d: 0.16, 90 d: 0.28
