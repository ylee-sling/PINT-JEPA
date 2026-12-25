#!/usr/bin/env bash
# (a) ERA5 fetch + validation.
#
# Downloads the 6-hourly 64x32 ERA5 zarr of WeatherBench 2 year by year (1979-2022), forms daily means, validates them
# (checksum, NaN, kelvin / m/s ranges, gap-free whole years, latitude and longitude orientation of the data) and caches
# the result as data/era5_daily_32x64.pt (~370 MB).  A valid cache is reused; --force downloads again.
#
#   bash scripts/fetch_era5.sh              download (if needed) and validate
#   bash scripts/fetch_era5.sh --force      download again
#   DATA_DIR=/mnt/ssd/data bash scripts/fetch_era5.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}; DATA_DIR=${DATA_DIR:-$PWD/data}
"$PY" -c "import xarray, zarr, gcsfs" 2>/dev/null || { echo "missing packages -> pip install xarray zarr gcsfs"; exit 1; }
"$PY" src/fetch_era5_wb2.py --self-test                                  # conversion / cache / validator logic on fabricated data (no network, seconds)
"$PY" src/fetch_era5_wb2.py --data_dir "$DATA_DIR" "$@"                  # download year by year with progress lines, validate, cache
"$PY" src/fetch_era5_wb2.py --data_dir "$DATA_DIR" --validate-only       # re-read the cache from disk: checksum + full validation
echo "OK: $DATA_DIR/era5_daily_32x64.pt is ready  ->  bash scripts/timing_check.sh"
