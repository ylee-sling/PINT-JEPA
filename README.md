# PINT-JEPA Block-Flow decoder — v2 (L4-ready)

Pipeline of the Block-Flow technical note for one NVIDIA L4 (24 GB):
data → upstream PINT-JEPA → frozen latents → decoders → Experiments 1–3 → extended horizons → per-seed metrics and
figures → multi-seed summary.

v2 adds the architectures and settings that the CPU sandbox pointed to:

- **`d3_anchor`** (primary): the block flow generates only a residual around the frozen D0 point forecast.
- **`d2_cdrop`**: direct block flow with block-level context dropout and latent conditioning at every U-Net block.
- **Spherical correlated prior** (default for both) and a **Heun (RK2) sampler**. Evaluation default: Heun, J = 8.
  The sandbox showed that J = 3 is not converged; the pipeline now checks solver convergence in every run.
- ERA5 fetch with validation and caching, `--require_era5`, multi-seed runs, a horizon evaluation at 1 / 7 / 30 / 90 (/ 365)
  days, Plan-B off by default.

`results/SANDBOX_VERIFICATION_REPORT.md` has the sandbox evidence behind these choices.

## The three commands

```bash
pip install -r requirements.txt

# (a) ERA5 fetch + validation  ->  data/era5_daily_32x64.pt   (needs: pip install xarray zarr gcsfs)
bash scripts/fetch_era5.sh

# (b) 1000-step timing check on the L4 (own work directory; prints steps/s and the projected run time)
bash scripts/timing_check.sh

# (c) full 3-seed production run on ERA5
bash scripts/run_production.sh          # = SEEDS="0 1 2" bash run_all.sh --require_era5
```

Run (c) inside `tmux` or with `nohup`. It can be interrupted and restarted; finished stages are skipped, so set
`EXTRA`, `STEPS_*` and `DECODERS` before the first run of a work directory.

`run_all.sh` starts with `python src/smoke_test.py --device cuda` and `python src/smoke_test.py --audit --preset l4`
(12 s and 22 s on the 2-core CPU), so a CUDA-specific problem shows up before any long stage.

Into the GitHub repository:

```bash
unzip -o pint_jepa_l4_v2.zip -d /path/to/PINT-JEPA      # the archive has no wrapper folder
cd /path/to/PINT-JEPA && git add -A && git commit -m "PINT-JEPA block-flow v2" && git push
```

`.gitignore` keeps `data/`, `work*/`, checkpoints and array files out of the repository and tracks `src/`, `scripts/`
and `results/*.{json,png,md,txt}`. A full `l4` run copies its light results into `results/`, ready to commit.

## Status: what was run and what was not

No GPU was available where this package was written. Everything below ran on a 2-core CPU.

| Check | Result |
|---|---|
| Smoke test (`python src/smoke_test.py`): d0, d2, d2_cdrop, d3_anchor, 10 evaluation jobs, horizon hook, aggregate, figures | passed, 12 s |
| Smoke test, all variants and jobs (`--full`), also with `--amp bf16` (CPU autocast) and through the ERA5 cache format with a real calendar (`--era5-format`) | passed before the last change (the sampler defaults); not repeated after it |
| Device audit (`python src/smoke_test.py --audit --preset l4`): 90-day context, every decoder, Euler and Heun, rollout to 365 days, on torch's `meta` device | passed, 22 s. Three injected device bugs in the new code paths were caught |
| `run_all.sh` with `PRESET=smoke DEVICE=cpu SEEDS="0 1" --run_planb --prior_ablation`; resume; stale-checkpoint guard (exit 3); `--require_era5` with a missing cache, a corrupted cache, a `prep` from another tier (exit 2) and with a valid ERA5-format cache; `scripts/timing_check.sh` at smoke size | passed before the last change; not repeated after it |
| ERA5 helper self-test (`python src/fetch_era5_wb2.py --self-test`): conversion, cache round-trip, checksum, 9 broken variants rejected | passed |
| `d3_anchor` trained in the sandbox (synthetic data, 1,200 steps) and evaluated on 203 forecasts | done; results in `results/SANDBOX_VERIFICATION_REPORT.md`. It missed its spread target at Heun J = 3 and met it at Heun J = 8 on a 26-forecast subset |
| `d2_cdrop`, `d2_corr`, `_nophys`, `_iid` variants | smoke test and audit only; never trained beyond 2 steps |
| **Anything on CUDA** | **not run** |
| ERA5 download | not run (the bucket is unreachable from the sandbox) |
| `l4` preset training (step counts, learning rates, widths, timing) | not run; sized by estimate |

## Decoders

All decoders read the same frozen latent rollout `Z` and frozen seasonal branch `S` and share one U-Net backbone.

| Tag | What it is | Latent conditioning | Boundary context | Prior | In the default run |
|---|---|---|---|---|---|
| `d0` | deterministic frame-wise decoder; frozen anchor of `d3_anchor` | added at the bottleneck | – | – | yes |
| `d1` | independent block flow | added at the bottleneck | observed state at block 1 only | iid | yes |
| `d2` | conditioned block flow (v1) | added at the bottleneck | previous state, always | iid | yes |
| `conly` | preceding weather only | none (Z masked) | previous state | iid | yes |
| `d2_corr` | `d2` with the spherical prior | added at the bottleneck | previous state | spherical | yes |
| `d2_cdrop` | `d2` + context dropout + FiLM | FiLM in every residual block, both scales | previous state, dropped with p = 0.30 | spherical | yes |
| `d3_anchor` | D0-anchored residual block flow | FiLM in every residual block; anchor as input | previous residual, dropped with p = 0.20 | spherical | yes |
| `planb` | `d2` + cross-year difference loss | added at the bottleneck | previous state | iid | `--run_planb` |
| `<tag>_iid`, `<tag>_corr` | prior ablation of any flow decoder | | | iid / spherical | `--prior_ablation` trains `d2_cdrop_iid`, `d3_anchor_iid` |
| `<tag>_nophys` | the same decoder without the terminal-state physics terms | | | | by hand |
| `d2cn` | `d2` with the v1 index-space kernel (sandbox reference) | | | v1 kernel | by hand |

**`d3_anchor`.** `Y_b = sg(Ŷ_b^det) + R_b`. The frozen D0 computes `Ŷ^det` on the fly from the same frozen latents; no
gradient reaches it. The flow matches the residual `R_b = Y_b − Ŷ_b^det` from spherical noise, conditioned on
`(Z_b, Ŝ_b, Ŷ_b^det, ΔC_{b−1})`, where `ΔC_{b−1}` is the previous block's last-day residual. At block 1,
`ΔC_0 = C_0 − Ŷ^det_{t+1}`: the frozen D0 has lead times 1…K only, so the observed state is compared with the anchor's
first forecast day instead of a lead-0 anchor. The loss is flow matching on the residual plus the terminal-state terms
below. No data term regresses a sample onto the truth.

**`d2_cdrop`.** With probability 0.30 a training block gets a zeroed context and `has_context = 0` (a channel and an
embedding flag), so the vector field must be able to build a block from `(Z_b, Ŝ_b)` alone.

**Latent conditioning (`d2_cdrop`, `d3_anchor`).** The token latents of the five block days are projected per day to a
spatial map (two 1×1 layers), upsampled, and used to modulate every residual block at 16×32 and 8×16
(`h ← GN(x)·(1 + γ(Z)) + β(Z)`, zero-initialised). The v1 decoders inject the same projection once, at the bottleneck.

**Terminal-state physics (all flow decoders).** On a sub-batch, a J-step sample is generated with gradients, the full
state is rebuilt (anchor + residual for `d3_anchor`), mapped to K and m/s, and `L_spat` and `L_couple` are evaluated on
it, including the day pair that straddles the block boundary. Flow time ρ and physical day t stay separate: no spatial
or time derivative is applied to a state at ρ < 1. Weights: 0.02 each. `L_spat` compares the derivatives of a sample
with those of the verifying truth, so it is a weak per-sample pull towards the truth; `<tag>_nophys` removes both terms
if you want to measure that pull.

## Prior and sampler

**Spherical prior** (`prior_len_km = 700`, `prior_m = 2`, `prior_phi = 0.7`):
`ξ = N · (I − ηΔ_S²)^(−m) · W`, with `W` spherical white noise (variance 1/area per cell), `η = L²`, and the same discrete
Laplace–Beltrami operator the physics uses. It is diagonal in zonal wavenumber and tridiagonal in latitude with zero
flux at the poles, so longitude is periodic and short zonal waves are removed towards the poles. `N` divides out the
exact per-latitude variance: every grid cell has variance 1 (checked to 1e-9). Across the five days of a block the noise
is AR(1) with lag-1 correlation 0.7. `--prior iid` (or the tag suffix `_iid`) switches a decoder to white noise.

**Sampler.** `--ode_solver {euler,heun}`, `--j_steps J` (evaluation), `--set j_train=J` (training-time terminal
samples and scheduled sampling). Defaults at `l4`: Heun, J = 8 for evaluation (16 network evaluations per block), J = 4
during training.

In the sandbox, Heun J = 3 gave `d3_anchor` a spread/skill ratio of 0.28 at days 16–30; the same weights gave 0.71 at
J = 4 (51 forecasts) and 0.89 at J = 8 (26 forecasts), with CRPS falling from 1.73 to 1.43 and 1.38. So the step count
is read off a sweep, not assumed:

- the sweep job evaluates Euler J = 1, 2, 4, 8 and Heun J = 2, 3, 4, 8, 16 on every second evaluation init;
- `metrics.json → exp1.solver_check` compares the default sampler with the finest one of each sweep, and
  `digest.txt` prints `NOT CONVERGED` when spread/skill differs by more than 0.05 or CRPS by more than 2 %;
- `python src/run_eval.py d3_anchor@heun16` evaluates any decoder with any sampler on the full evaluation set.

J = 4 for training is motivated by that sweep and was not tested by training.

## Data

- **ERA5 (tier 1).** `scripts/fetch_era5.sh` reads the 6-hourly 64×32 ERA5 zarr of WeatherBench 2 year by year
  (1979–2022, a progress line per year, three attempts per year), forms daily means and writes
  `data/era5_daily_32x64.pt` (about 370 MB) with a sha256 checksum. Split: train 1979–2015, validation 2016–2018,
  test 2019–2022.
  The daily mean is the average of the four 6-hourly analyses; the preprint (Eq. 82) averages 24 hourly fields.
- **Validation**, on download and on every load: checksum; shapes; NaN; T in kelvin (170–345 K, area mean 270–300 K,
  with a hint if the data look like °C); wind in m/s; gap-free whole calendar years; grid coordinates; and three checks
  on the data themselves — row 0 is the Antarctic end, July is warmer than January at 59° N, and the Tibetan Plateau
  cell is colder than the Sahara cells at 31° N. The last three catch a flipped latitude axis (wrong sign of ∂/∂φ and
  wrong cos φ weights) and a shifted or reversed longitude axis, which coordinate arrays alone would not reveal.
- **`--require_era5`** stops the run before any training if the cache is missing, fails validation, or if `work/prep`
  was prepared from another tier. Without the flag, the `l4` preset falls back to the synthetic generator and says so
  in a banner at the start and at the end.
- **Synthetic (tier 2)**: the sandbox generator, 18 years of 365 days.
- `metrics.json → data.tier` records the tier of every result.

## Presets

| Field | `smoke` | `sandbox` | `l4` |
|---|---|---|---|
| Purpose | seconds-long sanity run | what was trained on the CPU | the GPU run |
| Data | dummy | synthetic, 18 years (12 / 2 / 4) | ERA5 (with `--require_era5`) |
| Context / horizon / block | 6 / 15 / 5 days | 30 / 30 / 5 | 90 / 30 / 5 |
| Horizon evaluation `k_eval` | 1, 7, 20 | 1, 7, 30, 90 | 1, 7, 30, 90 (`--horizons_365` adds 365) |
| Latent width, predictor depth | 16, 1 | 96, 2 | 192, 4 |
| Upstream steps × batch | 2 × 4 | 1,500 × 16 | 12,000 × 32 |
| U-Net widths | 8 / 16 | 64 / 128 | 128 / 256 |
| Decoder steps × batch | 2 × 4 | 1,200 × 16 | 10,000 × 64 |
| Ensemble size, evaluation sampler | 3, Heun J = 2 | 10, Euler J = 2 | 10, Heun J = 8 |
| Training-time sampler (`j_train`) | Heun J = 2 | Euler J = 2 | Heun J = 4 |
| ODE sweep | Euler 1, 2; Heun 2 | Euler 1, 2, 4, 8; Heun 2, 3, 4; every 4th init | Euler 1, 2, 4, 8; Heun 2, 3, 4, 8, 16; every 2nd init |

Parameter counts at `l4`: upstream 3.64 M, D0 3.73 M, v1 flow decoders 4.04 M, `d2_cdrop` 4.51 M, `d3_anchor` 4.58 M.

The `l4` step counts, batch sizes and learning rates (5e-4, 500 warm-up steps) are estimates. Nothing was trained at
this size. I have no measured L4 timing; (b) gives you one before you commit to the three-seed run.

**Disk.** Each seed has its own upstream and therefore its own frozen latents: about 12 GB per seed on ERA5, 36 GB for
three seeds. `run_all.sh` checks the free space before training and stops if it is short.
`EXTRA="--set train_stride=2"` halves the training latents.

## Running

```bash
bash run_all.sh --require_era5                              # one seed
SEEDS="0 1 2" bash run_all.sh --require_era5                # three seeds + cross-seed summary
SEEDS="0 1 2" bash run_all.sh --require_era5 --prior_ablation --horizons_365
bash run_all.sh --require_era5 --run_planb                  # adds Plan-B
DECODERS="d0 d2 d3_anchor" bash run_all.sh --require_era5   # subset (d0 is added automatically when d3_anchor is asked for)
bash run_all.sh --help
```

Stages per seed: upstream → export latents → decoders (`PARALLEL` at a time; `d0` first, `d3_anchor*` after it) →
evaluation jobs → horizon evaluation → aggregate, figures, digest. Then the cross-seed summary.

A checkpoint that was trained with a different step count than the run asks for stops the run (exit 3) instead of being
reused. That is why the timing check writes to `work_timing/`.

**Plan-B is off by default.** The sandbox pre-screening rejected it under the tail-calibration rule of the technical
note: it improved days 1–15 but gave no significant long-range gain (ACC of the days 15–30 mean +0.02 [−0.02, +0.06]),
and made days 16–30 CRPS and both tail Brier scores significantly worse. `--run_planb` trains and evaluates it anyway.

Stages by hand (use the same `--preset`, `--seed` and `--set` values for every stage of one work directory):

```bash
python src/data.py --preset l4 --set data=era5
python src/upstream.py --preset l4 --device cuda --seed 0
python src/export_latents.py --preset l4 --device cuda --seed 0
python src/train_decoder.py d0 --preset l4 --device cuda --seed 0
python src/train_decoder.py d3_anchor --preset l4 --device cuda --seed 0
python src/train_decoder.py d3_anchor --prior iid --preset l4 --device cuda --seed 0      # stored as d3_anchor_iid
python src/run_eval.py d3_anchor swap_d3_anchor jsweep_d3_anchor d3_anchor@heun16 --preset l4 --device cuda --seed 0
python src/eval_horizons.py --k_eval 1 7 30 90 365 --preset l4 --device cuda --seed 0
python src/aggregate.py --preset l4 --seed 0 && python src/make_figures.py --preset l4 --seed 0
python src/aggregate_seeds.py --preset l4 --seeds 0 1 2
```

### Outputs

```
data/era5_daily_32x64.pt                 ERA5 cache (ignored by git)
work/prep/                               split and train-only statistics, shared by all seeds
work/seed{S}/runs/<model>/               model.pt, log.json, config.json
work/seed{S}/frozen/                     frozen latents (float16), latent_health.json
work/seed{S}/results/                    metrics.json, digest.txt, horizons.json, horizons.md, two figures, raw/*.npz
work/seed{S}/logs/                       stage logs, stage_times.tsv
work/results_multiseed/summary.{json,md} mean ± std over seeds; paired block bootstrap pooled over seeds
results/                                 light copies of the above (tracked by git) + the sandbox report
```

`metrics.json` holds Experiments 1–3 with 95 % moving-block bootstrap intervals, the sampler of every job, ODE sweeps,
the solver-convergence check, chain diagnostics (`exp1.chain`: how far each ensemble mean sits from the D0 anchor, whether
that difference has skill, and how much members change from day to day), latency, data tier and configuration. The multi-seed summary reports two different uncertainties: the standard deviation
across training seeds, and bootstrap intervals over forecasts for paired differences (evaluation inits and sampling
noise are identical for every model and seed).

### Horizon evaluation

`src/eval_horizons.py` rolls the frozen upstream out to the longest horizon from test inits that leave room for it,
decodes every lead with the upstream's lightweight decoder, and scores it against climatology and persistence at
`k_eval`. The matched D0 is scored up to day 30, where its lead-time embedding ends. Leads beyond 30 days extrapolate
the recursive predictor past its training horizon; the block-flow decoders are defined for 30 days and are not part of
this evaluation.

## Mixed precision

`--amp bf16` (default on CUDA) follows this policy. No GradScaler is needed for bf16.

| Component | Precision |
|---|---|
| U-Net trunk of every decoder (16×32 and 8×16 stages, including the FiLM layers) | bf16 |
| Upstream frame encoder and EMA target encoder | bf16 |
| GRU temporal context, latent rollout (context block + predictor) | float32 (`--set amp_predictor=true` switches the rollout to bf16) |
| Lightweight decoder and seasonal branch | float32 |
| U-Net full-resolution output stage, ODE state (Euler and Heun), noise prior, flow-matching target, D0 anchor output | float32 |
| Spherical gradient, Laplace–Beltrami, `L_temp`, `L_spat`, `L_couple`, all metrics | float32, enforced inside `sphere.py` / `physics.py` |
| Calendar phases ω·t | float64 |

The latent rollout stays in float32 because its output feeds the seasonal branch, whose second time-difference is
compared with σ_temp ≈ 0.002 K/day². On the trained sandbox upstream (CPU bf16, 96 validation windows) `L_temp` is
0.734 in float32, 0.737 with this policy and 4.98 with the rollout under bf16. TF32 is off for matmul and cuDNN, so the
float32 regions are true float32. CUDA bf16 uses the same number format but was not measured.

## Layout

```
run_all.sh                 pipeline driver (flags, seeds, stage-level resume)
scripts/fetch_era5.sh      (a) ERA5 fetch + validation
scripts/timing_check.sh    (b) 1000-step timing check
scripts/run_production.sh  (c) 3-seed production run
scripts/diag_sampler_context.py   inference diagnostic: sampler and context variants, anchor / residual decomposition
src/config.py              presets, common flags, device and precision helpers
src/sphere.py              grid, area weights, spherical gradient / Laplace–Beltrami
src/physics.py             inverse normalisation, L_temp, L_spat, L_couple (always float32)
src/datagen.py             synthetic atmosphere (tier 2) and dummy data (smoke test)
src/data.py                data tiers, ERA5 cache + validation, split, train-only statistics, calendar
src/fetch_era5_wb2.py      WeatherBench 2 → data/era5_daily_32x64.pt
src/upstream.py            PINT-JEPA backbone + training
src/export_latents.py      freeze, latent scale normalisation, rank diagnostics, export
src/decoders.py            BlockUNet, D0, block flow decoders, spherical prior, Euler / Heun
src/train_decoder.py       decoder variants and training
src/evalcore.py            evaluation set, forecast generators, per-forecast metrics
src/run_eval.py            evaluation jobs (ensembles, sampler variants, swaps, ODE sweeps, latency)
src/eval_horizons.py       extended rollout evaluation at k_eval
src/aggregate.py           per-seed metrics.json with block-bootstrap intervals
src/aggregate_seeds.py     cross-seed summary
src/make_figures.py        two figures per seed
src/digest.py              text digest of metrics.json
src/runinfo.py             helper for run_all.sh (config values, tier, checkpoint steps, disk, timing projection)
src/smoke_test.py          smoke test, device audit
results/                   SANDBOX_VERIFICATION_REPORT.md, sandbox_* metrics and figures; L4 results are copied here
```

Every script takes `--preset {l4,sandbox,smoke}`, `--device {auto,cuda,cuda:N,cpu}`, `--amp {auto,bf16,none}`,
`--work DIR`, `--data_dir DIR`, `--seed S` and `--set key=value` for any preset field.

## Requirements

Python ≥ 3.9. Tested with torch 2.16.0, numpy 2.5.3, scipy 1.18.1, matplotlib 3.11.2, CPU only. The code uses nothing
newer than torch 2.1 as far as I know, but older versions were not tested. The fetch helper additionally needs
`xarray`, `zarr` and `gcsfs`.
