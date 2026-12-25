#!/usr/bin/env bash
# PINT-JEPA block-flow pipeline (v3) on one NVIDIA L4 (24 GB VRAM):
#   data -> upstream PINT-JEPA -> frozen latents -> decoders -> Experiments 1-3 -> extended horizons
#        -> per-seed metrics + figures -> multi-seed summary (mean +/- std, paired block bootstrap)
#
#   bash run_all.sh --require_era5                      one seed (0), l4 preset, bf16 autocast, ERA5 mandatory
#   SEEDS="0 1 2" bash run_all.sh --require_era5        production run: three seeds
#   EVAL_SPLIT=val bash run_all.sh --require_era5       the same pipeline scored on the VALIDATION years (selection run)
#   bash scripts/timing_check.sh                        1000-step timing run in its own work directory (do this first)
#
# v3: every training run keeps the checkpoint with the lowest validation loss (--set select=best, the default; select=last
# is the v2 behaviour), and EVAL_SPLIT chooses the years the evaluation stages score.  Choose step budgets, samplers and
# variants with EVAL_SPLIT=val; run the default (test) once, with the configuration fixed.  Both can share one WORK.
#
# Flags
#   --require_era5     abort unless the validated ERA5 cache data/era5_daily_32x64.pt is used (never fall back to synthetic data)
#   --fetch_era5       build that cache first if it is missing (needs network access and: pip install xarray zarr gcsfs)
#   --run_planb        also train and evaluate the Plan-B decoder (off by default: the sandbox pre-screening rejected it)
#   --prior_ablation   also train d2_cdrop_iid and d3_anchor_iid (iid versus spherical correlated prior)
#   --horizons_365     add the 365-day horizon to the extended rollout evaluation
#
# Every stage writes to $WORK and is skipped when its output exists, so an interrupted run resumes at the stage that
# stopped.  A checkpoint trained with a different step count than the one requested is an error, not a silent reuse.
# FORCE=1 redoes everything.
#
# Environment variables
#   SEEDS      seeds to run, e.g. "0 1 2"               default "0"       -> $WORK/seed{S}/
#   PRESET     l4 | sandbox | smoke                     default l4
#   DEVICE     cuda | cuda:N | cpu | auto               default cuda
#   AMP        auto | bf16 | none                       default auto (= bf16 on CUDA)
#   WORK       output directory                         default ./work
#   DATA_DIR   raw-data cache                           default ./data    (smoke preset: $WORK/data)
#   DATA       auto | era5 | synthetic                  default: preset value (l4: auto); --require_era5 forces era5
#   STEPS_UP   optimisation steps of the upstream       default: preset value
#   STEPS_DEC  optimisation steps of each decoder       default: preset value
#   DECODERS   decoders to train                        default "d0 d1 d2 conly d2_corr d2_cdrop d3_anchor"
#   PARALLEL   decoders trained at the same time        default 2
#   K_EVAL     horizons of the extended rollout         default: preset value (l4: "1 7 30 90")
#   EVAL_SPLIT test | val: years scored by stages 4-7   default test -> $WORK/seed{S}/results/; val -> results_val/
#   RESULTS    folder for the light, git-tracked copies default ./results for a full l4 run, otherwise empty (= no copy)
#   EXTRA      extra flags for every stage              e.g. EXTRA="--set m_ens=20 --set select=last" (set before the first run)
#   PREFLIGHT  0 skips the smoke test + audit           default 1
#   PYTHON     interpreter                              default python3
set -euo pipefail
cd "$(dirname "$0")"

REQUIRE_ERA5=0; FETCH_ERA5=0; RUN_PLANB=0; PRIOR_ABLATION=0; H365=0
for arg in "$@"; do
  case "$arg" in
    --require_era5)   REQUIRE_ERA5=1 ;;
    --fetch_era5)     FETCH_ERA5=1 ;;
    --run_planb)      RUN_PLANB=1 ;;
    --prior_ablation) PRIOR_ABLATION=1 ;;
    --horizons_365)   H365=1 ;;
    -h|--help)        awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "run_all.sh: unknown flag '$arg' (see --help)"; exit 64 ;;
  esac
done

PRESET=${PRESET:-l4}; DEVICE=${DEVICE:-cuda}; AMP=${AMP:-auto}; WORK=${WORK:-$PWD/work}; DATA=${DATA:-}
SEEDS=${SEEDS:-0}; PARALLEL=${PARALLEL:-2}; FORCE=${FORCE:-0}; PREFLIGHT=${PREFLIGHT:-1}; PY=${PYTHON:-python3}
DECODERS=${DECODERS:-"d0 d1 d2 conly d2_corr d2_cdrop d3_anchor"}
EVAL_SPLIT=${EVAL_SPLIT:-test}
case "$EVAL_SPLIT" in
  test) RES=results;     MULTI=results_multiseed;     SUF="";     LBL=test ;;
  val)  RES=results_val; MULTI=results_multiseed_val; SUF="_val"; LBL=validation ;;
  *) echo "run_all.sh: EVAL_SPLIT must be test or val (got '$EVAL_SPLIT')"; exit 64 ;;
esac
[[ "${EXTRA:-}" == *eval_split=* ]] && { echo "run_all.sh: set the evaluation years with EVAL_SPLIT=test|val, not through EXTRA"; exit 64; }
[[ "$RUN_PLANB" == 1 && " $DECODERS " != *" planb "* ]] && DECODERS="$DECODERS planb"
if [[ "$PRIOR_ABLATION" == 1 ]]; then
  for d in d2_cdrop_iid d3_anchor_iid; do [[ " $DECODERS " == *" $d "* ]] || DECODERS="$DECODERS $d"; done
fi
# order: d0 first (it is the frozen anchor of d3_anchor), anchor decoders last
ORDERED=""; ANCHORED=""
for d in $DECODERS; do if [[ "$d" == d3_anchor* ]]; then ANCHORED+=" $d"; elif [[ "$d" != d0 ]]; then ORDERED+=" $d"; fi; done
if [[ " $DECODERS " == *" d0 "* || -n "$ANCHORED" ]]; then ORDERED="d0$ORDERED"; fi
DECODERS="$ORDERED$ANCHORED"
if [[ -z "${DATA_DIR:-}" ]]; then if [[ "$PRESET" == smoke ]]; then DATA_DIR="$WORK/data"; else DATA_DIR="$PWD/data"; fi; fi
if [[ -z "${RESULTS+x}" ]]; then
  if [[ "$PRESET" == l4 && -z "${STEPS_UP:-}" && -z "${STEPS_DEC:-}" ]]; then RESULTS="$PWD/results"; else RESULTS=""; fi
fi
[[ "$REQUIRE_ERA5" == 1 ]] && DATA=era5

read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
COMMON=(--preset "$PRESET" --device "$DEVICE" --amp "$AMP" --work "$WORK" --data_dir "$DATA_DIR" --set "eval_split=$EVAL_SPLIT"
        ${DATA:+--set "data=$DATA"} ${STEPS_UP:+--set "up_steps=$STEPS_UP"} ${STEPS_DEC:+--set "dec_steps=$STEPS_DEC"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
INFO=(--preset "$PRESET" --device cpu --work "$WORK" --data_dir "$DATA_DIR" --set "eval_split=$EVAL_SPLIT"
      ${DATA:+--set "data=$DATA"} ${STEPS_UP:+--set "up_steps=$STEPS_UP"} ${STEPS_DEC:+--set "dec_steps=$STEPS_DEC"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
mkdir -p "$WORK"
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT

T_START=$SECONDS
stage() { echo; echo "=== [$(date +%H:%M:%S)  +$(( (SECONDS - T_START) / 60 )) min] $* ==="; }
has()   { [[ "$FORCE" != 1 && -e "$1" ]]; }
loud()  { echo; echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"; printf '!!  %s\n' "$@"; echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"; echo; }

stage "environment"
"$PY" - <<'PYEOF'
import torch, sys
print("python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA build", torch.version.cuda, "| cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU:", p.name, f"{p.total_memory / 2**30:.1f} GB", "| bf16 supported:", torch.cuda.is_bf16_supported())
PYEOF
read -r UP_STEPS DEC_STEPS SELECT <<< "$("$PY" src/runinfo.py get up_steps dec_steps select "${INFO[@]}")"
echo "preset $PRESET | seeds: $SEEDS | upstream $UP_STEPS steps | decoders ($DEC_STEPS steps each): $DECODERS"
echo "checkpoint selection: select=$SELECT | evaluation years: $LBL -> seed{S}/$RES/"
echo "work: $WORK | data cache: $DATA_DIR | tracked results: ${RESULTS:-<not copied>}"

# ---------------------------------------------------------------------------------------------- ERA5 gate
ERA5_FILE="$DATA_DIR/era5_daily_32x64.pt"
if [[ "$FETCH_ERA5" == 1 && ! -e "$ERA5_FILE" ]]; then
  stage "ERA5: download from WeatherBench 2 and validate -> $ERA5_FILE"
  "$PY" src/fetch_era5_wb2.py "${INFO[@]}"
fi
if [[ "$REQUIRE_ERA5" == 1 ]]; then
  stage "ERA5 required: checking $ERA5_FILE"
  if [[ ! -e "$ERA5_FILE" ]]; then
    loud "--require_era5: $ERA5_FILE does not exist." "Build it first:   bash scripts/fetch_era5.sh     (or add --fetch_era5)" "Nothing was trained. No synthetic fallback."
    exit 2
  fi
  "$PY" src/fetch_era5_wb2.py --validate-only "${INFO[@]}" || { loud "--require_era5: the ERA5 cache failed validation (message above). Nothing was trained."; exit 2; }
fi

if [[ "$PREFLIGHT" == 1 ]]; then
  stage "preflight: smoke test on $DEVICE (tiny dummy data, 2 batches per model) + shape/device audit of the $PRESET preset"
  "$PY" src/smoke_test.py --device "$DEVICE" --amp "$AMP"
  "$PY" src/smoke_test.py --audit --preset "$PRESET" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

# ---------------------------------------------------------------------------------------------- data (shared by all seeds)
stage "data: split + train-only statistics (shared by all seeds)"
mkdir -p "$WORK/logs"
if has "$WORK/prep/stats.json"; then echo "skip (exists)"; else "$PY" src/data.py "${COMMON[@]}" 2>&1 | tee "$WORK/logs/data.log" | tail -n 6; fi
TIER=$("$PY" src/runinfo.py tier "${INFO[@]}")
echo "DATA TIER IN USE: $TIER"
if [[ "$REQUIRE_ERA5" == 1 && "$TIER" != tier1_era5* ]]; then
  loud "--require_era5: $WORK/prep was prepared from '$TIER', not from ERA5." "Use another WORK directory or FORCE=1."
  exit 2
fi
if [[ "$PRESET" == l4 && "$TIER" != tier1_era5* ]]; then
  loud "This l4 run uses '$TIER', NOT ERA5." "Every number it produces is a synthetic-data result. Use --require_era5 for the real run."
fi

# disk space for the frozen latents (float16 rollouts, one set per seed) -- checked before any training starts
N_NEW=0; for SEED in $SEEDS; do { [[ "$FORCE" != 1 && -e "$WORK/seed$SEED/frozen/latent_health.json" ]]; } || N_NEW=$((N_NEW + 1)); done
if (( N_NEW > 0 )); then
  GB_SEED=$("$PY" src/runinfo.py disk "${INFO[@]}")
  GB_NEED=$("$PY" -c "print(f'{$GB_SEED * $N_NEW + 2:.0f}')")
  GB_FREE=$(( $(df -Pk "$WORK" | awk 'NR==2 {print $4}') / 1048576 ))
  echo "frozen latents: ${GB_SEED} GB per seed, $N_NEW seed(s) to export -> about ${GB_NEED} GB needed, ${GB_FREE} GB free under $WORK"
  if (( GB_FREE < GB_NEED )); then
    loud "Not enough disk space under $WORK: about ${GB_NEED} GB needed, ${GB_FREE} GB free." \
         "Options: EXTRA=\"--set train_stride=2\" (halves the training latents), fewer SEEDS per call, or WORK=/path/on/a/larger/disk."
    exit 4
  fi
fi

# ---------------------------------------------------------------------------------------------- one seed
run_seed() {
  local SEED=$1
  local SD="$WORK/seed$SEED"; local LOGS="$SD/logs" RAW="$SD/$RES/raw"
  local SC=("${COMMON[@]}" --seed "$SEED") SI=("${INFO[@]}" --seed "$SEED")
  mkdir -p "$LOGS"
  local t_stage
  tick() { t_stage=$SECONDS; }
  tock() { printf '%s\t%s\n' "$1" "$(( SECONDS - t_stage ))" >> "$LOGS/stage_times.tsv"; }
  # usable checkpoint?  (exit 3 if it was trained with another step count or saved with another selection rule)
  ckpt_ok() {
    [[ "$FORCE" == 1 ]] && return 1
    local have sel; read -r have sel <<< "$("$PY" src/runinfo.py ckpt "$1" "${SI[@]}")"
    [[ "$have" == none ]] && return 1
    if [[ "$have" != unknown && "$have" != "$2" ]]; then
      loud "$SD/runs/$1 was trained for $have steps, but this run asks for $2." "Use another WORK directory, or FORCE=1 to retrain."
      exit 3
    fi
    if [[ "$sel" != "$SELECT" ]]; then
      loud "$SD/runs/$1/model.pt was saved with select=$sel, but this run asks for select=$SELECT." \
           "Use another WORK directory, FORCE=1 to retrain, or EXTRA=\"--set select=$sel\" to keep using these checkpoints."
      exit 3
    fi
    return 0
  }

  stage "seed $SEED  1/7 upstream PINT-JEPA, $UP_STEPS steps (log: $LOGS/upstream.log)"
  if ckpt_ok upstream "$UP_STEPS"; then echo "skip (exists)"; else
    tick
    "$PY" src/upstream.py "${SC[@]}" 2>&1 | tee "$LOGS/upstream.log" | grep --line-buffered -E "VAL|^\[upstream\]|Error|error" || true
    [[ -e "$SD/runs/upstream/model.pt" ]] || { echo "upstream training failed, see $LOGS/upstream.log"; exit 1; }
    tock upstream
  fi

  stage "seed $SEED  2/7 freeze + export latents"
  if has "$SD/frozen/latent_health.json"; then echo "skip (exists)"; else
    tick
    "$PY" src/export_latents.py "${SC[@]}" 2>&1 | tee "$LOGS/export.log" | grep -E "^\[export\]|gamma_star" || true
    [[ -e "$SD/frozen/latent_health.json" ]] || { echo "export failed, see $LOGS/export.log"; exit 1; }
    tock export
  fi

  stage "seed $SEED  3/7 decoders:$( printf ' %s' $DECODERS )  ($PARALLEL at a time; logs: $LOGS/train_<name>.log)"
  train_one() {
    if "$PY" src/train_decoder.py "$1" "${SC[@]}" > "$LOGS/train_$1.log" 2>&1; then
      echo "   trained $1   $(grep -o 'model.pt = step .*' "$LOGS/train_$1.log" | tail -n 1)"
      grep "WARNING" "$LOGS/train_$1.log" | sed 's/^/   /' || true
    else
      echo "   FAILED  $1   (see $LOGS/train_$1.log)"; tail -n 5 "$LOGS/train_$1.log"; return 1
    fi
  }
  local pids=() d p
  tick
  for d in $DECODERS; do
    if ckpt_ok "$d" "$DEC_STEPS"; then echo "   skip $d (exists)"; continue; fi
    if [[ "$d" == d3_anchor* ]]; then                         # the residual flow needs the finished, frozen D0
      for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done; pids=()
      [[ -e "$SD/runs/d0/model.pt" ]] || { echo "$d needs a trained d0 (the anchor); add d0 to DECODERS"; exit 1; }
    fi
    train_one "$d" & pids+=($!)
    if (( ${#pids[@]} >= PARALLEL )); then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
  done
  for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done
  tock decoders

  stage "seed $SEED  4/7 evaluation on the $LBL years (Experiments 1-3, ODE sweeps, latency)"
  local JOBS=(clim climens persist d0lite) TODO=() j
  for d in $DECODERS; do
    case "$d" in
      d0)                 JOBS+=(d0 swap_d0) ;;
      d1)                 JOBS+=(d1 zonly swap_d1 jsweep_d1) ;;
      d2)                 JOBS+=(d2 swap_d2 jsweep_d2) ;;
      d2_corr|d2cn)       JOBS+=("$d" "jsweep_$d") ;;
      conly|d2nophys)     JOBS+=("$d" "jsweep_$d") ;;         # v3: the context-only decoder is in the sampler sweep too
      d2_cdrop|d3_anchor) JOBS+=("$d" "${d}_noctx" "swap_$d" "jsweep_$d") ;;
      *_nophys)           JOBS+=("$d" "swap_$d" "jsweep_$d") ;;   # v3: control without terminal-state physics, with its sampler sweep
      *)                  JOBS+=("$d" "swap_$d") ;;           # planb, prior ablations (d3_anchor_iid, ...)
    esac
  done
  for j in "${JOBS[@]}"; do has "$RAW/$j.npz" || TODO+=("$j"); done
  has "$RAW/latency.json" || TODO+=(latency)
  if (( ${#TODO[@]} )); then
    tick
    "$PY" src/run_eval.py "${TODO[@]}" "${SC[@]}" 2>&1 | tee "$LOGS/eval$SUF.log" | grep --line-buffered -E "^\[[a-z0-9_@]+\] [0-9.]+s|^eval inits|Error|error" || true
    for j in "${TODO[@]}"; do [[ "$j" == latency || -e "$RAW/$j.npz" ]] || { echo "evaluation job $j failed, see $LOGS/eval$SUF.log:"; tail -n 4 "$LOGS/eval$SUF.log"; exit 1; }; done
    tock eval
  else echo "skip (all raw results exist)"; fi

  stage "seed $SEED  5/7 extended rollout evaluation on the $LBL years, K_eval = ${K_EVAL:-preset}$( [[ $H365 == 1 ]] && echo ' + 365' )"
  if has "$SD/$RES/horizons.json"; then echo "skip (exists)"; else
    tick
    local KE=(); [[ -n "${K_EVAL:-}" ]] && read -r -a KE <<< "$K_EVAL"
    if [[ "$H365" == 1 ]]; then
      (( ${#KE[@]} )) || read -r -a KE <<< "$("$PY" src/runinfo.py get k_eval "${SI[@]}" | tr -d '(),')"
      KE+=(365)
    fi
    "$PY" src/eval_horizons.py "${SC[@]}" ${KE[@]+--k_eval "${KE[@]}"} 2>&1 | tee "$LOGS/horizons$SUF.log" | grep -v "^   horizons:" | tail -n 12
    [[ -e "$SD/$RES/horizons.json" ]] || { echo "horizon evaluation failed, see $LOGS/horizons$SUF.log"; exit 1; }
    tock horizons
  fi

  stage "seed $SEED  6/7 aggregate + figures"
  tick
  "$PY" src/aggregate.py "${SC[@]}" 2>&1 | tee "$LOGS/aggregate$SUF.log" | tail -n 1
  "$PY" src/make_figures.py "${SC[@]}"
  "$PY" src/digest.py "${SC[@]}" > "$SD/$RES/digest.txt"
  tock aggregate

  stage "seed $SEED  7/7 results ($LBL years)"
  echo "   $SD/$RES/: metrics.json  digest.txt  horizons.md  exp1_block_flow_overview.png  exp2_exp3_hypotheses.png"
  if [[ -n "$RESULTS" ]]; then
    mkdir -p "$RESULTS"
    cp "$SD/$RES/metrics.json"  "$RESULTS/metrics${SUF}_seed$SEED.json"
    cp "$SD/$RES/digest.txt"    "$RESULTS/digest${SUF}_seed$SEED.txt"
    cp "$SD/$RES/horizons.json" "$RESULTS/horizons${SUF}_seed$SEED.json"
    cp "$SD/$RES/horizons.md"   "$RESULTS/horizons${SUF}_seed$SEED.md"
    cp "$SD/$RES/exp1_block_flow_overview.png" "$RESULTS/exp1_block_flow_overview${SUF}_seed$SEED.png"
    cp "$SD/$RES/exp2_exp3_hypotheses.png"     "$RESULTS/exp2_exp3_hypotheses${SUF}_seed$SEED.png"
    echo "   copied to $RESULTS/ (git-tracked): *${SUF}_seed$SEED.{json,txt,md,png}"
  fi
}

DONE_SEEDS=()
for SEED in $SEEDS; do run_seed "$SEED"; DONE_SEEDS+=("$SEED"); done

stage "multi-seed summary (seeds: ${DONE_SEEDS[*]}; $LBL years)"
"$PY" src/aggregate_seeds.py --seeds "${DONE_SEEDS[@]}" "${INFO[@]}" > "$WORK/logs/aggregate_seeds$SUF.log" 2>&1 || { tail -n 20 "$WORK/logs/aggregate_seeds$SUF.log"; exit 1; }
sed -n '1,24p' "$WORK/$MULTI/summary.md"
if [[ -n "$RESULTS" ]]; then
  cp "$WORK/$MULTI/summary.json" "$RESULTS/multiseed_summary${SUF}.json"
  cp "$WORK/$MULTI/summary.md"   "$RESULTS/multiseed_summary${SUF}.md"
fi

stage "done in $(( (SECONDS - T_START) / 60 )) min   (data tier: $TIER; evaluation years: $LBL)"
echo "per seed:    $WORK/seed{$(echo "${DONE_SEEDS[*]}" | tr ' ' ',')}/$RES/"
echo "multi-seed:  $WORK/$MULTI/summary.md"
[[ -n "$RESULTS" ]] && echo "git-tracked: $RESULTS/   ->   git add results && git commit -m 'L4 results' && git push"
exit 0
