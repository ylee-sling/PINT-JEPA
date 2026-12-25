#!/usr/bin/env bash
# (c) Full 3-seed L4 production run on ERA5.
#
# Per seed: upstream PINT-JEPA -> frozen latents -> d0, d1, d2, conly, d2_corr, d2_cdrop, d3_anchor -> Experiments 1-3,
# ODE sweeps (Euler J = 1, 2, 4, 8; Heun J = 2, 3, 4, 8, 16), latency -> horizons K_eval = 1, 7, 30, 90 -> metrics + figures.
# Then the cross-seed summary (mean +/- std, paired block bootstrap).  Light results are copied to results/ (git-tracked).
#
#   bash scripts/run_production.sh                          seeds 0 1 2
#   bash scripts/run_production.sh --prior_ablation         + d2_cdrop_iid, d3_anchor_iid
#   bash scripts/run_production.sh --horizons_365           + the 365-day horizon
#   bash scripts/run_production.sh --run_planb              + Plan-B (rejected by the sandbox pre-screening; off by default)
#   SEEDS="3 4" bash scripts/run_production.sh              more seeds later (the summary covers the seeds of that call;
#                                                           python src/aggregate_seeds.py --work work   summarises all seeds on disk)
#
# Safe to interrupt and restart: finished stages are skipped.  Run it inside tmux / nohup.
set -euo pipefail
cd "$(dirname "$0")/.."
export SEEDS="${SEEDS:-0 1 2}"
exec bash run_all.sh --require_era5 "$@"
