#!/usr/bin/env bash
# Selection run: the whole pipeline, with Experiments 1-3 and the horizon evaluation scored on the VALIDATION years
# (ERA5: 2016-2018).  Use it to choose step budgets, samplers and decoder variants; then run scripts/run_production.sh
# once, with the configuration fixed, to score the test years.  Both can use the same WORK directory: trained models and
# frozen latents are shared, only the evaluation stages are repeated.
#
#   bash scripts/run_validation.sh                            seed 0 -> $WORK/seed0/results_val/
#   SEEDS="0 1 2" STEPS_UP=3000 bash scripts/run_validation.sh
#
# No forecast is scored against the test years in this mode.  (The export stage still writes the test-year latents and a
# test-year latent-error diagnostic into frozen/latent_health.json; the digest of a validation run does not print it.)
# Same flags and environment variables as run_all.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export SEEDS="${SEEDS:-0}" EVAL_SPLIT=val
exec bash run_all.sh --require_era5 "$@"
