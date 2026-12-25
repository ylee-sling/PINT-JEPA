# Horizon evaluation (test split, 153 forecasts, data tier: tier2_synthetic_generator, seed 0)

Recursive latent rollout of the frozen upstream; leads beyond 30 days extrapolate past the training horizon.

| Model | RMSE 1 d (K) | RMSE 7 d (K) | RMSE 30 d (K) | RMSE 90 d (K) | RMSE 365 d (K) | ACC 1 d | ACC 7 d | ACC 30 d | ACC 90 d | ACC 365 d |
|---|---|---|---|---|---|---|---|---|---|---|
| Climatology | 3.09 | 3.08 | 3.06 | 3.06 | 2.98 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Persistence | 1.78 | 3.85 | 4.04 | 4.22 | 4.32 | 0.827 | 0.212 | 0.129 | 0.054 | -0.007 |
| PINT-JEPA rollout + lightweight decoder | 1.97 | 2.79 | 3.03 | 3.12 | 3.63 | 0.787 | 0.405 | 0.147 | 0.049 | 0.008 |
| PINT-JEPA rollout + matched D0 (leads <= 30) | 1.38 | 2.67 | 3.04 | – | – | 0.896 | 0.489 | 0.141 | – | – |

Seasonal branch RMSE against the harmonic reference S_ref (K): 1 d: 0.38, 7 d: 0.34, 30 d: 0.33, 90 d: 0.70, 365 d: 1.93
