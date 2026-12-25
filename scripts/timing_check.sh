#!/usr/bin/env bash
# (b) 1000-step timing check on the L4.
#
# Runs the complete pipeline (one seed, all default decoders, full-size evaluation) with 1,000 optimisation steps per
# model in its own work directory, then prints steps/s per model and the projected duration of the production run.
# Nothing is written to work/ or results/, so the production run cannot pick up these short checkpoints.
#
#   bash scripts/timing_check.sh                       ERA5 (fails loudly if the cache is missing)
#   STEPS=300 bash scripts/timing_check.sh             shorter
#   REQUIRE_ERA5=0 bash scripts/timing_check.sh        allow the synthetic tier (timings are similar: 18 instead of 44 years)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}; STEPS=${STEPS:-1000}; N_SEEDS=${N_SEEDS:-3}
export WORK=${WORK:-$PWD/work_timing} RESULTS="" SEEDS=0 STEPS_UP=$STEPS STEPS_DEC=$STEPS
FLAGS=(); [[ "${REQUIRE_ERA5:-1}" == 1 ]] && FLAGS+=(--require_era5)
bash run_all.sh ${FLAGS[@]+"${FLAGS[@]}"} "$@"
"$PY" src/runinfo.py timing --seeds "$N_SEEDS" --preset "${PRESET:-l4}" --device cpu --work "$WORK" ${EXTRA:-}
echo
echo "GPU memory while training: watch -n 5 nvidia-smi   (the l4 models are small; PARALLEL=3 is an option if memory allows)"
echo "Delete $WORK when done. Production run:  bash scripts/run_production.sh"
