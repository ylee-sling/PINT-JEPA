#!/usr/bin/env bash
# Re-score FROZEN models with a larger ensemble (diagnostic: trains nothing, selects nothing).
#
# Ensemble-mean scores (RMSE, ACC, the ACC of the d15-30 mean, cross-year difference skill) carry sampling noise of
# order spread^2 / M, and how much of it averages out over a window depends on how persistent each decoder's member
# noise is.  CRPS is the fair (ensemble-size-adjusted) estimator.  Re-scoring the same models and inits with M = 50
# shows which differences between decoders survive a larger ensemble.  The noise is common random numbers: the first
# 10 members of the M = 50 ensemble are the members of the M = 10 run.
#
#   SRC=$PWD/work_v3 bash scripts/eval_ensemble_size.sh                  # M = 50, seeds 0 1 2, test years, Heun 16
#   SRC=$PWD/work_v3 SEEDS=0 bash scripts/eval_ensemble_size.sh          # one seed first
#   SRC=$PWD/work_v3 EVAL_SPLIT=val bash scripts/eval_ensemble_size.sh   # validation years
#
# Writes to DST (default ${SRC}_m${M}): seed{S}/runs and seed{S}/frozen are symlinks into SRC, so the models and latents
# are read in place and nothing in SRC is written.  Light results are copied to RESULTS (default results_v3/m${M}).
# Resumable: a job whose raw file exists is skipped.
#
# Environment (defaults):  SRC (required)  M=50  SEEDS="0 1 2"  EVAL_SPLIT=test  J=16 (Heun steps, as in the run being
# re-scored)  JOBS=<deterministic references + every flow decoder and its no-context variants>  PRESET=l4  DEVICE=cuda
# AMP=auto  DATA=era5  DATA_DIR=<repo>/data  DST  RESULTS  PYTHON=python  EXTRA (extra --set flags, e.g. eval_bs=8 if
# memory is short)
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=${SRC:?set SRC to the work directory that holds the trained models, e.g. SRC=\$PWD/work_v3}
SRC=$(cd "$SRC" && pwd)
M=${M:-50}; SEEDS=${SEEDS:-"0 1 2"}; EVAL_SPLIT=${EVAL_SPLIT:-test}; J=${J:-16}
PRESET=${PRESET:-l4}; DEVICE=${DEVICE:-cuda}; AMP=${AMP:-auto}; DATA=${DATA:-era5}; DATA_DIR=${DATA_DIR:-$PWD/data}
DST=${DST:-${SRC}_m$M}; PY=${PYTHON:-python}
RESULTS=${RESULTS-$PWD/results_v3/m$M}
JOBS=${JOBS:-"clim climens persist d0 d1 d2 conly d2_corr d2_cdrop d2_cdrop_noctx d3_anchor d3_anchor_noctx d3_anchor_nophys"}
case "$EVAL_SPLIT" in test) RES=results; MULTI=results_multiseed; SUF="" ;; val) RES=results_val; MULTI=results_multiseed_val; SUF="_val" ;;
  *) echo "EVAL_SPLIT must be test or val"; exit 64 ;; esac
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
COMMON=(--preset "$PRESET" --device "$DEVICE" --amp "$AMP" --work "$DST" --data_dir "$DATA_DIR" --set "data=$DATA"
        --set "eval_split=$EVAL_SPLIT" --set "m_ens=$M" --set "j_steps=$J" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})

[[ -e "$SRC/prep/stats.json" ]] || { echo "no $SRC/prep/stats.json: SRC must be a finished work directory"; exit 2; }
[[ "$DST" != "$SRC" ]] || { echo "DST must differ from SRC"; exit 64; }
mkdir -p "$DST/logs"
[[ -e "$DST/prep" ]] || ln -s "$SRC/prep" "$DST/prep"
T_START=$SECONDS
echo "re-scoring frozen models of $SRC with M = $M members (Heun $J), $EVAL_SPLIT years -> $DST"
DONE=()
for S in $SEEDS; do
  for d in runs frozen; do
    [[ -d "$SRC/seed$S/$d" ]] || { echo "missing $SRC/seed$S/$d"; exit 2; }
    mkdir -p "$DST/seed$S"; [[ -e "$DST/seed$S/$d" ]] || ln -s "$SRC/seed$S/$d" "$DST/seed$S/$d"
  done
  mkdir -p "$DST/seed$S/logs" "$DST/seed$S/$RES/raw"
  TODO=()
  for j in $JOBS; do [[ -e "$DST/seed$S/$RES/raw/$j.npz" ]] || TODO+=("$j"); done
  echo "=== seed $S: ${#TODO[@]} of $(wc -w <<< "$JOBS") jobs to run   (+$(( (SECONDS - T_START) / 60 )) min)"
  if (( ${#TODO[@]} )); then
    "$PY" src/run_eval.py "${TODO[@]}" --seed "$S" "${COMMON[@]}" 2>&1 | tee "$DST/seed$S/logs/eval_m$M$SUF.log" | grep --line-buffered -E "saved|Error|error" || true
    for j in "${TODO[@]}"; do [[ -e "$DST/seed$S/$RES/raw/$j.npz" ]] || { echo "job $j failed:"; tail -n 6 "$DST/seed$S/logs/eval_m$M$SUF.log"; exit 1; }; done
  fi
  "$PY" src/aggregate.py --seed "$S" "${COMMON[@]}" > "$DST/seed$S/logs/aggregate_m$M$SUF.log" 2>&1 || { tail -n 20 "$DST/seed$S/logs/aggregate_m$M$SUF.log"; exit 1; }
  "$PY" src/digest.py --seed "$S" "${COMMON[@]}" > "$DST/seed$S/$RES/digest.txt"
  DONE+=("$S")
  if [[ -n "$RESULTS" ]]; then
    mkdir -p "$RESULTS"
    cp "$DST/seed$S/$RES/metrics.json" "$RESULTS/metrics${SUF}_seed$S.json"
    cp "$DST/seed$S/$RES/digest.txt"   "$RESULTS/digest${SUF}_seed$S.txt"
  fi
done
"$PY" src/aggregate_seeds.py --seeds "${DONE[@]}" "${COMMON[@]}" > "$DST/logs/aggregate_seeds_m$M$SUF.log" 2>&1 || { tail -n 20 "$DST/logs/aggregate_seeds_m$M$SUF.log"; exit 1; }
if [[ -n "$RESULTS" ]]; then
  cp "$DST/$MULTI/summary.md" "$RESULTS/multiseed_summary$SUF.md"; cp "$DST/$MULTI/summary.json" "$RESULTS/multiseed_summary$SUF.json"
fi
echo "=== done in $(( (SECONDS - T_START) / 60 )) min.  Multi-seed summary: $DST/$MULTI/summary.md${RESULTS:+   (copied to $RESULTS/)}"
