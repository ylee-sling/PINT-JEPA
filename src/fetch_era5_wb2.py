"""Tier-1 data: build and validate data/era5_daily_32x64.pt from WeatherBench 2.

Source (public Google Cloud bucket, listed in the WeatherBench 2 data guide,
https://weatherbench2.readthedocs.io/en/latest/data-guide.html):

    gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr

6-hourly ERA5 on the 64 x 32 equiangular grid without poles (5.625 deg) -- the grid this code uses.
Variables read: 2m_temperature, 10m_u_component_of_wind, 10m_v_component_of_wind.
Daily means are the average of the four 6-hourly analyses (00/06/12/18 UTC).  The preprint (Eq. 82) averages 24 hourly
fields, so these daily means differ slightly from an hourly-mean product.

What the script does
  1. downloads year by year (progress line per year, 3 attempts per year), converts to (time, lat south-to-north, lon 0..354 E);
  2. validates: 4 analyses per day, no NaN, kelvin / m/s ranges, gap-free whole years, grid coordinates, and the physical
     orientation of the data (Antarctic row colder than Arctic row, July warmer than January at 59 N, Tibetan Plateau colder
     than the Sahara at 31 N) -- see data.validate_era5;
  3. caches the result as data/era5_daily_32x64.pt (float32 tensors + sha256 checksum, ~370 MB).  A valid cache is reused.

STATUS: the download itself was NOT run where this package was written (that sandbox had no network access to the
bucket).  The conversion, cache and validation logic is tested by `python src/fetch_era5_wb2.py --self-test`, which
uses a fabricated dataset with the same variable names, a scrambled dimension order and descending latitude, and checks
that Celsius data, north-to-south data, NaNs and missing days are all rejected.

Requires:  pip install xarray zarr gcsfs
Usage:     python src/fetch_era5_wb2.py [--src ZARR] [--first 1979] [--last 2022] [--force] [--validate-only]  + common flags (--data_dir DIR)
           python src/fetch_era5_wb2.py --self-test          conversion / cache / validator test on fabricated data (no network)
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VARS = {"T": "2m_temperature", "U": "10m_u_component_of_wind", "V": "10m_v_component_of_wind"}
SRC = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
LAT = -87.1875 + 5.625 * np.arange(32)
LON = 5.625 * np.arange(64)


def daily_year(ds, year):
    """One calendar year of an xarray Dataset (any dimension order / latitude orientation) -> dict of daily-mean arrays
    (n_days, 32, 64) with latitude ascending, plus the dates and the number of analyses per day."""
    lat = "latitude" if "latitude" in ds.dims else "lat"
    lon = "longitude" if "longitude" in ds.dims else "lon"
    sub = ds[list(VARS.values())].sel(time=slice(f"{year}-01-01", f"{year}-12-31T23:59:59")).load()
    sub = sub.sortby(lat).sortby(lon).transpose("time", lat, lon)
    if not (np.allclose(sub[lat].values, LAT, atol=1e-3) and np.allclose(sub[lon].values, LON, atol=1e-3)):
        raise SystemExit(f"unexpected grid: lat {sub[lat].values[:2]} ... {sub[lat].values[-2:]}, lon {sub[lon].values[:2]} ... {sub[lon].values[-2:]}")
    per_day = sub[VARS["T"]].isel({lat: 0, lon: 0}).resample(time="1D").count().values
    if per_day.min() != per_day.max():
        raise SystemExit(f"{year}: uneven number of analyses per day ({per_day.min()} ... {per_day.max()})")
    daily = sub.resample(time="1D").mean()
    out = {k: np.ascontiguousarray(daily[v].values, dtype=np.float32) for k, v in VARS.items()}
    return out, daily["time"].values.astype("datetime64[D]"), int(per_day[0])


def build(ds, first, last, log=print, attempts=3):
    """Year-by-year conversion with progress lines and retries -> T, U, V, dates, analyses per day."""
    parts, dates, t_all, n_years = {k: [] for k in VARS}, [], time.time(), last - first + 1
    per_day = None
    for n, year in enumerate(range(first, last + 1), 1):
        t = time.time()
        for a in range(1, attempts + 1):
            try:
                out, d, pd_ = daily_year(ds, year)
                break
            except SystemExit:
                raise
            except Exception as e:                           # transient network errors: retry with back-off
                if a == attempts:
                    raise SystemExit(f"{year}: download failed after {attempts} attempts ({type(e).__name__}: {e})")
                log(f"[fetch] {year}: attempt {a} failed ({type(e).__name__}), retrying ...")
                time.sleep(5 * a)
        if len(d) not in (365, 366):
            raise SystemExit(f"{year}: {len(d)} days found, expected a whole calendar year")
        per_day = pd_ if per_day is None else per_day
        for k in VARS:
            parts[k].append(out[k])
        dates.append(d)
        el = time.time() - t_all
        log(f"[fetch] {year}  {len(d)} days x {pd_} analyses  T {out['T'].min():6.1f} ... {out['T'].max():6.1f} K   {time.time() - t:5.1f} s   "
            f"({n}/{n_years} years, {el / 60:.1f} min elapsed, ~{el / n * (n_years - n) / 60:.1f} min left)")
    return tuple(np.concatenate(parts[k]) for k in VARS) + (np.concatenate(dates), per_day)


def describe(info, meta=None):
    s = (f"{info['n_days']} days {info['first_day']} ... {info['last_day']};  T {info['T_min']:.1f} ... {info['T_max']:.1f} K (area mean {info['T_area_mean']:.1f} K);  "
         f"max |u| {info['U_absmax']:.1f}, max |v| {info['V_absmax']:.1f} m/s")
    if meta:
        s += f";  sha256 {str(meta.get('sha256', ''))[:16]}...;  source {meta.get('source', '?')}"
    return s


def self_test():
    """Conversion, cache round-trip and validation on fabricated data (no network)."""
    import tempfile, xarray as xr, torch
    from data import save_era5, load_era5, validate_era5
    # ---- 1. conversion: (time, longitude, latitude) order, latitude descending, 6-hourly, a leap year ----
    tm = np.arange("2019-12-30T00", "2021-01-03T00", np.timedelta64(6, "h"), dtype="datetime64[h]").astype("datetime64[ns]")
    lat, lon = LAT[::-1].copy(), LON.copy()
    hour = (tm.astype("datetime64[h]").astype(int) % 24)[:, None, None]
    day = (tm.astype("datetime64[D]") - np.datetime64("2020-01-01")).astype(int)[:, None, None]
    base = lon[None, :, None] * 0.01 + lat[None, None, :]                     # (1, lon, lat)
    data = {VARS["T"]: 250.0 + base + day + hour, VARS["U"]: base + 0.1 * day, VARS["V"]: -base + 0.0 * day}
    ds = xr.Dataset({k: (("time", "longitude", "latitude"), v.astype(np.float32)) for k, v in data.items()}, coords=dict(time=tm, longitude=lon, latitude=lat))
    T, U, V, dates, per_day = build(ds, 2020, 2020, log=lambda *a: None)
    assert per_day == 4 and T.shape == (366, 32, 64) and str(dates[0]) == "2020-01-01" and str(dates[59]) == "2020-02-29"
    d = np.arange(366)[:, None, None]
    grid = LON[None, None, :] * 0.01 + LAT[None, :, None]
    assert np.abs(T - (250.0 + grid + d + 9.0)).max() < 1e-3, "daily mean / orientation of T"     # mean of hours 0, 6, 12, 18 = 9
    assert np.abs(U - (grid + 0.1 * d)).max() < 1e-3 and np.abs(V + grid).max() < 1e-3, "orientation of U / V"
    # ---- 2. cache round-trip with checksum ----
    rng = np.random.default_rng(0)
    dates = np.arange("2001-01-01", "2003-01-01", dtype="datetime64[D]"); n = len(dates)
    lat2 = np.deg2rad(LAT)[None, :, None]
    doy = (dates - dates.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)[:, None, None]
    T = (291.0 - 45.0 * np.sin(lat2) ** 2 - 12.0 * (lat2 < -1.2) + 12.0 * np.sin(lat2) * np.cos(2 * np.pi * (doy - 200) / 365.25) + rng.normal(size=(n, 32, 64))).astype(np.float32)
    T[:, 21, 14:19] -= 22.0                                                   # a "plateau" at 79-101 E, 31 N
    U = (5.0 * rng.normal(size=(n, 32, 64))).astype(np.float32); V = (4.0 * rng.normal(size=(n, 32, 64))).astype(np.float32)
    tmp = os.path.join(tempfile.mkdtemp(), "era5_daily_32x64.pt")
    save_era5(tmp, T, U, V, dates, source="self-test")
    T2, U2, V2, d2, meta = load_era5(tmp)
    assert np.array_equal(T, T2) and np.array_equal(d2, dates) and len(meta["sha256"]) == 64
    info = validate_era5(T2, U2, V2, d2, meta["lat"], meta["lon"])
    # ---- 3. the validator must reject wrong units, orientation, NaN, gaps and a corrupted file ----
    def rejected(what, *a, **k):
        try:
            validate_era5(*a, **k)
        except SystemExit as e:
            return str(e)
        raise AssertionError(f"validator accepted {what}")
    msgs = [rejected("Celsius", T - 273.15, U, V, dates), rejected("north-to-south data", T[:, ::-1].copy(), U, V, dates),
            rejected("longitude shifted by 180 deg", np.roll(T, 32, axis=2), U, V, dates), rejected("descending latitude coordinate", T, U, V, dates, LAT[::-1]),
            rejected("NaN", np.where(np.arange(n)[:, None, None] == 5, np.nan, T), U, V, dates), rejected("missing day", T[1:], U[1:], V[1:], dates[1:]),
            rejected("gap", np.delete(T, 100, 0), np.delete(U, 100, 0), np.delete(V, 100, 0), np.delete(dates, 100)), rejected("wind in km/h", T, U * 30.0, V, dates)]
    blob = torch.load(tmp, weights_only=True); blob["T"][3, 3, 3] += 1.0; torch.save(blob, tmp)
    try:
        load_era5(tmp); raise AssertionError("corrupted cache accepted")
    except SystemExit as e:
        msgs.append(str(e))
    print("fetch_era5_wb2 self-test passed: daily means, axis order, ascending latitude, leap day, cache round-trip + checksum;")
    print(f"  validator accepted the reference data ({describe(info)}) and rejected {len(msgs)} broken variants, e.g.")
    for m in (msgs[0], msgs[1], msgs[2], msgs[-1]):
        print("   -", m[:170])


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test(); sys.exit(0)
    from config import C, mkdirs, script_args
    from data import save_era5, load_era5, validate_era5

    def build_args(p):
        p.add_argument("--src", default=SRC); p.add_argument("--first", type=int, default=C.era5_first); p.add_argument("--last", type=int, default=C.era5_last)
        p.add_argument("--force", action="store_true", help="download again even if a valid cache exists")
        p.add_argument("--validate-only", action="store_true", help="only validate the existing cache")
    a = script_args(__doc__, build_args)
    os.makedirs(C.dir_data, exist_ok=True)
    if os.path.exists(C.era5_file) and not a.force:
        T, U, V, dates, meta = load_era5(C.era5_file)                             # verifies the checksum
        info = validate_era5(T, U, V, dates, meta["lat"], meta["lon"], geo=not meta.get("synthetic", False))
        y0, y1 = int(str(dates[0])[:4]), int(str(dates[-1])[:4])
        if y0 <= a.first and y1 >= a.last:
            print(f"[fetch] valid cache {C.era5_file}: {describe(info, meta)}"); sys.exit(0)
        print(f"[fetch] the cache covers {y0}-{y1}, not {a.first}-{a.last}: downloading again")
    if a.validate_only:
        raise SystemExit(f"[fetch] nothing to validate: {C.era5_file} does not exist or does not cover {a.first}-{a.last}")
    try:
        import xarray as xr
    except ImportError:
        raise SystemExit("[fetch] missing packages: pip install xarray zarr gcsfs")
    print(f"[fetch] opening {a.src} ...", flush=True)
    try:
        ds = xr.open_zarr(a.src, storage_options={"token": "anon"} if a.src.startswith("gs://") else None, chunks=None)
    except Exception as e:
        raise SystemExit(f"[fetch] could not open the dataset ({type(e).__name__}: {e}).\n        Check network access to the bucket and that xarray, zarr and gcsfs are installed; "
                         "the available datasets are listed in the WeatherBench 2 data guide.")
    missing = [v for v in VARS.values() if v not in ds]
    if missing:
        raise SystemExit(f"[fetch] variables {missing} not found; the dataset has: {sorted(ds.data_vars)[:40]}")
    T, U, V, dates, per_day = build(ds, a.first, a.last, log=lambda *x: print(*x, flush=True))
    info = validate_era5(T, U, V, dates, LAT, LON)
    meta = save_era5(C.era5_file, T, U, V, dates, source=a.src, analyses_per_day=per_day)
    print(f"[fetch] wrote {C.era5_file} ({os.path.getsize(C.era5_file) / 2 ** 20:.0f} MB): {describe(info, meta)}")
