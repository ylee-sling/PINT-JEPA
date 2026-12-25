# Sandbox verification report — PINT-JEPA Block-Flow decoder

v1 findings, the v2 `d3_anchor` check, and the diagnosis of its narrow spread.

## 1. Scope

- **Where:** 2-core CPU sandbox, no GPU. **Data:** synthetic tier 2 (18 model years: 12 train / 2 validation / 4 test).
  Nothing here is an ERA5 result.
- **Budget:** `sandbox` preset (30-day context, latent width 96, U-Net 64/128). Upstream 1,500 steps, every decoder
  1,200 steps at batch 16, i.e. less than one pass over the training blocks.
- **Evaluation:** 203 date-aligned test forecasts, 10 members, the same noise for every model. Brackets are 95 %
  moving-block bootstrap intervals. Units: K.
- **v2 run:** only `d3_anchor` was trained (1,200 steps, 46 min, spherical prior, Heun J = 3 for the training-time
  samples) on the cached upstream, latents and D0. `d0` and `d2` are the cached v1 models.
- Read the numbers as directions, not as results: one seed, small models, synthetic data.

## 2. v1 findings (Euler J = 2 unless stated)

| Model | RMSE d1–5 | RMSE d16–30 | CRPS d1–5 | CRPS d6–15 | CRPS d16–30 | Spread/skill d16–30 | ACC of d15–30 mean |
|---|---|---|---|---|---|---|---|
| Climatology | 3.04 | 3.03 | 2.02 | 2.02 | 2.01 | – | 0.00 |
| Climatological ensemble | 3.17 | 3.17 | 1.40 | 1.40 | 1.40 | 1.01 | 0.00 |
| D0 deterministic | 1.85 | 2.99 | 1.19 | 1.82 | 1.96 | – | 0.27 |
| D1 independent block flow | 1.94 | 3.07 | 1.09 | 1.88 | 1.93 | 0.10 | 0.11 |
| D2 conditioned block flow | 1.79 | 3.24 | 1.00 | 1.80 | 1.98 | 0.13 | 0.03 |
| Latent only (D1, C₀ masked) | 2.40 | 3.07 | 1.41 | 1.88 | 1.93 | 0.10 | 0.11 |
| Preceding weather only | 1.81 | 3.31 | 1.01 | 1.85 | 2.09 | 0.13 | −0.01 |
| D2 + Plan-B | 1.67 | 3.44 | 0.89 | 1.73 | 2.05 | 0.21 | 0.05 |
| D2, v1 correlated prior | 1.74 | 3.25 | 0.91 | 1.68 | 1.88 | 0.20 | 0.05 |

1. **Seams.** Independent blocks have seams (boundary / interior day-to-day change 1.73 [1.67, 1.78]); conditioning on
   the preceding state removes them (D2 0.88 [0.87, 0.89]).
2. **Short range.** D2 beats D0 on days 1–5 (CRPS 1.00 vs. 1.19; cold-tail Brier skill +0.164 vs. +0.053).
3. **Long range.** D2 loses the latent signal: ACC of the days 15–30 mean 0.03 vs. 0.27 for D0. Swapping in another
   year's latent on the same date costs D0 its skill (ACC d16–30 0.166 → −0.048, drop 0.214 [0.145, 0.275]) and barely
   moves D2 (0.024 → −0.002, ensemble-mean change 0.21 K).
4. **Two Euler steps under-disperse by construction** (table in Section 4). D2 spread/skill at d16–30: 0.13, 0.26,
   0.48 for J = 2, 4, 8.
5. **Plan-B rejected**: better on days 1–15, no significant long-range gain (ACC of the d15–30 mean +0.02
   [−0.02, +0.06]), significantly worse d16–30 CRPS and tail Brier scores.
6. **The coupled residual does not rank members** (within-forecast Spearman −0.01).

Three corrections to how these numbers are sometimes read:

- **The latents are low-rank**: effective rank 9.3 of 96 at the encoder, falling to 5.9 at lead 30. That is not
  evidence of healthy latents, and it is unrelated to the float32 rollout guard (the sandbox trained in float32).
- **The bar for a probabilistic forecast at d16–30 is the climatological ensemble, CRPS 1.40.** D0's MAE (1.96) is a
  much weaker bar.
- **Part of D2's long-range "drift" was the sampler**, not the architecture (Section 4).

## 3. v2 check: `d3_anchor` against `d0` and `d2`

203 forecasts. `d2 (Heun 3)` is the cached v1 D2 sampled with the v2 sampler, so the last two model columns differ in
architecture, prior and training-time sampler, not in the evaluation sampler.

| | D0 | D2 (Euler 2) | D2 (Heun 3) | **D3-anchor (Heun 3)** | Clim. ensemble |
|---|---|---|---|---|---|
| RMSE d1–5 / d6–15 / d16–30 | 1.85 / 2.82 / 2.99 | 1.79 / 2.99 / 3.24 | 1.75 / 3.00 / 3.26 | **1.78 / 2.97 / 3.19** | 3.17 / 3.17 / 3.17 |
| CRPS d1–5 / d6–15 / d16–30 (MAE for D0) | 1.19 / 1.82 / 1.96 | 1.00 / 1.80 / 1.98 | 0.82 / 1.52 / 1.70 | **0.86 / 1.58 / 1.73** | 1.40 / 1.40 / 1.40 |
| ACC d1–5 / d6–15 / d16–30 | 0.782 / 0.344 / 0.166 | 0.793 / 0.236 / 0.024 | 0.803 / 0.249 / 0.034 | **0.797 / 0.249 / 0.060** | – |
| ACC of d15–30 mean | 0.268 | 0.030 | 0.046 | **0.092** | 0.00 |
| Spread/skill d1–5 / d6–15 / d16–30 | – | 0.18 / 0.14 / 0.13 | 0.56 / 0.40 / 0.37 | **0.40 / 0.29 / 0.28** | 1.01 |
| Day-1 RMSE | 1.35 | 0.77 | 0.76 | 0.82 | 3.17 |
| Seam excess | 0.81 [0.80, 0.82] | 0.88 [0.87, 0.89] | 1.04 [1.03, 1.04] | **1.08 [1.07, 1.09]** | 1.00 |
| Member power at k ≥ 10, d16–30 (truth = 1) | 0.05 | 0.10 | 3.32 | 0.46 | 0.80 |
| Member coupled residual (truth = 1) | 0.60 | 0.58 | 2.60 | 1.32 | 1.39 |
| Cold-tail Brier skill d1–5 / d16–30 | 0.053 / −0.069 | 0.164 / −0.205 | 0.257 / −0.134 | 0.281 / −0.073 | −0.060 / −0.061 |
| Cross-year same-date difference skill d16–30 | 0.208 | 0.132 | 0.108 | 0.166 | – |

Paired differences at d16–30:

| | ΔCRPS | ΔRMSE | ΔACC | ΔACC of d15–30 mean |
|---|---|---|---|---|
| D3 − D0 | −0.228 [−0.245, −0.208] | +0.197 [+0.172, +0.222] | −0.105 [−0.144, −0.068] | −0.176 [−0.240, −0.112] |
| D3 − D2 (Euler 2) | −0.254 [−0.279, −0.229] | −0.050 [−0.073, −0.023] | +0.037 [+0.022, +0.052] | +0.062 [+0.040, +0.084] |
| D3 − D2 (Heun 3) | +0.025 [+0.015, +0.035] | −0.074 [−0.088, −0.060] | +0.026 [+0.016, +0.036] | – |
| D3 − climatological ensemble | +0.333 [+0.303, +0.357] | +0.021 [−0.018, +0.059] | – | – |

### The four checks

| Check | Verdict at Heun J = 3 | Detail |
|---|---|---|
| 1. Cross-year latent swap | **not completed** | The swap run for D3 was stopped before it finished. Indirect evidence only: cross-year same-date difference skill at d16–30 is 0.166 for D3, between D2 (0.132) and D0 (0.208). |
| 2. Long-horizon drift | **failed** | Spread/skill 0.28, below the 0.45 target. ACC d16–30 0.060 against 0.166 for D0. CRPS 1.73 beats D0's MAE (1.96) and D2 at Euler 2 (1.98), but not D2 at the same sampler (1.70) and not the climatological ensemble (1.40). |
| 3. Seams | **marginal** | 1.08 [1.07, 1.09], just outside 0.85–1.05; no D1-style spike. It rises to 1.22–1.26 with better-resolved samplers (Section 4). |
| 4. L4 shape/device audit | **passed** | `--preset l4`, 90-day context, all decoders, both solvers, rollout to 365 days, on torch's `meta` device. Three injected device bugs in the new code paths were caught. |

**The same weights pass Check 2 with a better-resolved sampler** (Section 4): Heun J = 8 gives spread/skill 0.89 and
CRPS 1.38 at d16–30 on a 26-forecast subset. Check 3 does not improve.

### Extended horizons (frozen sandbox upstream, 153 test forecasts with room for 365 days)

Single lead days, not bin averages. Leads beyond 30 days extrapolate the recursive predictor past its training horizon.

| | RMSE 1 d | 7 d | 30 d | 90 d | 365 d | ACC 1 d | 7 d | 30 d | 90 d | 365 d |
|---|---|---|---|---|---|---|---|---|---|---|
| Climatology | 3.09 | 3.08 | 3.06 | 3.06 | 2.98 | 0 | 0 | 0 | 0 | 0 |
| Persistence | 1.78 | 3.85 | 4.04 | 4.22 | 4.32 | 0.827 | 0.212 | 0.129 | 0.054 | −0.007 |
| Rollout + lightweight decoder | 1.97 | 2.79 | 3.03 | 3.12 | 3.63 | 0.787 | 0.405 | 0.147 | 0.049 | 0.008 |
| Rollout + matched D0 (≤ 30 d) | 1.38 | 2.67 | 3.04 | – | – | 0.896 | 0.489 | 0.141 | – | – |

Seasonal-branch RMSE against the harmonic reference: 0.38, 0.34, 0.33, 0.70, 1.93 K at 1, 7, 30, 90, 365 days. Beyond
the 30-day training horizon the rollout falls behind climatology (3.12 vs. 3.06 at 90 days, 3.63 vs. 2.98 at 365 days)
and the seasonal branch drifts. The block-flow decoders are defined for 30 days and are not part of this table.

## 4. Why the spread was narrow

**Mostly the sampler, not the learned distribution.** Heun with three steps does not resolve the learned vector field,
and the autoregressive block chain amplifies the error.

### Evidence

**(a) Same weights, same noise, different samplers** (51 forecasts; last row 26 forecasts), d16–30:

| Sampler | Network evaluations per block | Spread/skill | CRPS | ACC of d15–30 mean | Member gradient (truth = 1) | Seam excess |
|---|---|---|---|---|---|---|
| Euler 1 | 1 | 0.82 | 1.67 | 0.045 | 0.64 | 0.89 |
| Euler 2 | 2 | 0.25 | 1.84 | 0.056 | 0.44 | 1.17 |
| Euler 4 | 4 | 0.50 | 1.56 | 0.094 | 0.54 | 1.16 |
| Euler 8 | 8 | 0.74 | 1.42 | 0.149 | 0.72 | 1.22 |
| Heun 2 | 4 | 0.41 | 1.64 | 0.075 | 0.47 | 1.24 |
| **Heun 3** | 6 | **0.28** | **1.73** | 0.089 | 0.39 | 1.08 |
| Heun 4 | 8 | 0.71 | 1.43 | 0.128 | 0.68 | 1.26 |
| Heun 8 | 16 | 0.89 | 1.38 | 0.270 | 0.83 | 1.23 |

Heun 3 is the worst Heun setting, worse than Heun 2. Heun 8 on its 26 forecasts, with Heun 3 on the same 26 in
brackets: spread/skill 0.77 / 0.85 / 0.89 (0.41 / 0.29 / 0.27), CRPS 0.73 / 1.27 / 1.38 (0.85 / 1.56 / 1.75),
RMSE d16–30 3.08 (3.22), ACC of the d15–30 mean 0.270 (0.092). The D0 anchor on those forecasts: RMSE 2.99, ACC of the
d15–30 mean 0.331.

**(b) What the under-resolved chain does** (203 forecasts, Heun 3). Write the D3 ensemble mean as anchor + ensemble-mean
residual.

- The ensemble-mean residual is 0.96 K RMS at d16–30. Sampling noise of a 10-member mean explains 0.27 K of it. The rest
  is a pattern shared by all members.
- That pattern has no skill: its correlation with (truth − anchor) is 0.35 at d1–5, −0.01 at d6–15, −0.05 at d16–30.
  Removing it returns D0 exactly (RMSE 2.99, ACC 0.166); keeping it gives 3.19 and 0.060.
- It is frozen: its pattern correlation between consecutive blocks is 0.90–0.94 from day 15 on. For (truth − anchor)
  the value is 0.22.
- Members barely move: day-to-day change inside blocks is 37 % of the truth's, and the spread stops growing at 0.8 K
  by day 7 while the error grows to 3.2 K.

So each under-dispersed block hands the next one nearly the same residual, the members stay on one storyline, and that
storyline dilutes the anchor's skill. With Heun 8 the member residual is 2.64 K (truth − anchor: 2.99 K) and the
ensemble-mean residual of 0.91 K is mostly the sampling noise of ten members (about 0.8 K).

**(c) What it is not.**

- *Not the context pathway alone.* Sampling without any boundary context keeps spread/skill at 0.27 (26 forecasts). It
  raises the ACC of the d15–30 mean to 0.188 and the seam excess to 1.71.
- *Not a mismatched prior.* Per zonal wavenumber, the ratio s of residual to prior standard deviation at 30–60° lies
  between 0.2 and 4 (T: 0.7 at k = 0, 2.1 at k = 6, 0.5 at k = 16). For the *optimal* linear-Gaussian flow with these
  ratios, Heun 3 would reach 82–93 % of the true spread. Retuning the prior (400 km, m = 1) changes that prediction by
  at most 0.06.
- *Not over-fitting.* Decoder validation losses track the training losses, and 1,200 steps is less than one epoch.

### The analytic part

For a Gaussian target of relative width s (target std / prior std in a mode) and the optimal velocity field, the ratio
of sampled to true spread is:

| s | Euler 2 | Euler 4 | Euler 8 | Heun 2 | Heun 3 | Heun 4 | Heun 8 | Heun 16 |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 0.10 | 0.28 | 0.54 | 2.60 | 1.85 | 1.51 | 1.13 | 1.04 |
| 0.3 | 0.28 | 0.59 | 0.78 | 1.13 | 1.05 | 1.03 | 1.02 | 1.01 |
| 1 | 0.50 | 0.72 | 0.85 | 0.94 | 0.98 | 0.99 | 1.00 | 1.00 |
| 2 | 0.40 | 0.68 | 0.83 | 0.77 | 0.91 | 0.96 | 0.99 | 1.00 |
| 5 | 0.19 | 0.48 | 0.72 | 0.38 | 0.60 | 0.74 | 0.94 | 0.99 |
| 10 | 0.10 | 0.28 | 0.54 | 0.20 | 0.34 | 0.46 | 0.77 | 0.94 |

Euler with few steps under-disperses for every s. That explains the v1 numbers and the Euler rows above (predicted for
the measured s of the temperature residual: 0.41, 0.68, 0.83; observed: 0.25, 0.50, 0.74). Heun is accurate only for s
between about 0.3 and 2. The learned field is harder than the optimal linear one: predicted 0.93 for Heun 3, observed
0.28, with a jump to 0.71 at Heun 4. I do not have an analytic account of that jump. The practical consequence does
not depend on one: **the step count has to come from a convergence sweep on the trained model.**

### Limits of this diagnosis

- The Heun 8 result rests on 26 forecasts and the sweep on 51. The effect (0.28 → 0.71 → 0.89) is far larger than
  their sampling noise, but the Heun 8 CRPS of 1.38 is not a 203-forecast number.
- Heun 8 may not be fully converged either; the sandbox sweep stopped there.
- D3 was trained with Heun 3 terminal samples and Heun 3 scheduled sampling. What a better-resolved training-time
  sampler changes is untested.

## 5. Code changes made because of this

| Change | Status |
|---|---|
| Evaluation sampler default **Heun J = 8** (`--j_steps`, was 3) | Supported by the table in 4(a). |
| Training-time samples (terminal physics, scheduled sampling) use a separate **`j_train` = 4** (was 3) | Motivated by Heun 4 vs. Heun 3 above. Not tested by training. |
| ODE sweep extended to Heun 2, 3, 4, 8, **16**, on every 2nd init at `l4` | – |
| `metrics.json → exp1.solver_check`: the default sampler is compared with the finest sampler of each sweep; the digest prints `NOT CONVERGED` if spread/skill differs by more than 0.05 or CRPS by more than 2 % | Run on the sandbox results (flags the Euler 2 default of every v1 model). |
| `metrics.json → exp1.chain`: frozen-pattern correlation, member day-to-day change, anchor / residual decomposition for every decoder | Run on the sandbox results. |
| `scripts/diag_sampler_context.py`: the inference diagnostic of 4(a)–(c) for any trained decoder | Ran in the sandbox. |

Tests run after these changes: the 12-second smoke test and the `l4` audit, both passed. Nothing was retrained. The
aggregate, digest and figure scripts were re-run on the stored sandbox results to produce the files next to this report.

## 6. What the L4 run has to settle

1. **Whether the anchor helps at all.** At matched Euler samplers on the same 51 forecasts, D3 and the v1
   correlated-prior D2 are indistinguishable (Euler 8: CRPS 1.42 vs. 1.42, spread/skill 0.74 vs. 0.73, ACC of the d15–30
   mean 0.149 vs. 0.165). The sandbox does not show an advantage of `d3_anchor` over `d2_corr`. Compare them at the
   converged sampler.
2. **Seams at converged samplers.** D3 sits at 1.22–1.26 for Euler 8, Heun 4 and Heun 8 (at Euler 8 the iid-prior D2
   has 1.07 and the v1 correlated-prior D2 1.16). The correlated priors correlate noise across the days inside a block
   and not across the boundary; `--set prior_phi=0` is the direct test. Untested.
3. **Finite ensemble.** A calibrated 10-member mean has about 5 % more RMSE than the conditional mean, so D3's
   ensemble-mean RMSE and ACC will sit below D0's even when the model is right. `--set m_ens=50` separates that from
   real drift.
4. `d2_cdrop`, the multi-seed path and everything at `l4` size were exercised only by the smoke test and the audit.
   CUDA, bf16 on CUDA and the ERA5 download were not run.

## 7. Reproduce

```bash
# sandbox preset: the v1 decoders, then d3_anchor as trained here (spherical prior, Heun 3 for training-time samples)
P="--preset sandbox --work work_sandbox"
python src/data.py $P && python src/upstream.py $P && python src/export_latents.py $P
for d in d0 d1 d2 conly planb d2cn; do python src/train_decoder.py $d $P; done
python src/train_decoder.py d3_anchor $P --ode_solver heun --set j_train=3
python src/run_eval.py clim climens persist d0lite d0 d1 zonly d2 conly planb d2cn swap_d0 swap_d2 swap_planb jsweep_d1 jsweep_d2 jsweep_d2cn $P
python src/run_eval.py d3_anchor jsweep_d3_anchor d2@heun3 $P --ode_solver heun --j_steps 3
python src/eval_horizons.py --k_eval 1 7 30 90 365 $P
python src/aggregate.py $P && python src/make_figures.py $P
python scripts/diag_sampler_context.py $P --ode_solver heun --j_steps 3        # Section 4, 26 forecasts
```

The cached v1 models came from the original sandbox code; retraining with this package reproduces their numbers
statistically, not digit for digit.

Files next to this report: `sandbox_metrics.json`, `sandbox_digest.txt`, `sandbox_horizons.{json,md}`,
`sandbox_d3_sampler_context_diagnostic.txt` (the Heun 8 row and the context variants),
`sandbox_exp1_block_flow_overview.png`, `sandbox_exp2_exp3_hypotheses.png`.

Three items in Section 4 came from one-off analysis scripts that are not in the package: the block-to-block
correlation of the ensemble-mean residual (0.90–0.94), the prior / residual spectral ratios s, and the analytic table
with the predictions derived from it. Everything else is in the files above.
