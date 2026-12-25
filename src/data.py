"""Data tiers, chronological split and strict train-only preprocessing (PINT-JEPA preprint Sections 3.5-3.7).

Tiers (config field `data`):
  era5       data/era5_daily_32x64.pt  (daily means on the 32 x 64 grid, written and validated by fetch_era5_wb2.py);
             chronological split by calendar year, preprint Table 2: train 1979-2015, val 2016-2018, test 2019-2022.
             Missing file -> hard error (this is what `run_all.sh --require_era5` relies on).
  synthetic  the multi-year spherical benchmark generator in datagen.py (what the CPU sandbox used)
  dummy      tiny random fields, smoke test only
  auto       era5 if the file exists, otherwise synthetic (announced loudly in the log)

The ERA5 file is validated every time it is loaded (`validate_era5`): checksum, shapes, NaN, units (kelvin, m/s),
gap-free whole calendar years, grid coordinates, and the physical orientation of the data itself (south-to-north
latitude, 0..360 E longitude) -- the spherical operators, cos(lat) weights and the calendar all depend on it.

Everything estimated here uses the TRAINING years only:
  mu(x), S_ref(x,t) (annual harmonic regression, Eqs. 90-94), area-weighted channel statistics (Eqs. 85-86),
  a smooth 3-harmonic daily climatology for ACC (Eq. 111-112), the restricted forcing parameterisation and
  effective diffusivity of the coupled prior (Eq. 51), and the characteristic residual scales sigma_j (Eq. 58).

Calendar: every day index carries a year index and a no-leap calendar date (0..364; 29 Feb = -1), so that "the same
calendar date in another year" (Plan-B partners, cross-year latent swap, climatological ensemble) is exact on real data.
"""
import os, json, hashlib
import numpy as np
import torch
import sphere as sp
from config import C, mkdirs


def harm_basis(t, n_harm):
    cols = [np.ones_like(t, dtype=np.float64)]
    for h in range(1, n_harm + 1):
        cols += [np.sin(h * C.omega * t), np.cos(h * C.omega * t)]
    return np.stack(cols, axis=-1)


def calendar(n, dates=None):
    """-> year index (n,), calendar date (n,), base year, number of calendar dates per year."""
    if dates is None:                                             # synthetic tiers: fixed-length model years
        t = np.arange(n)
        return t // C.year_len, t % C.year_len, 0, C.year_len
    d = np.asarray(dates).astype("datetime64[D]")
    y = d.astype("datetime64[Y]").astype(int) + 1970
    doy = (d - d.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)
    leap = ((y % 4 == 0) & (y % 100 != 0)) | (y % 400 == 0)
    cd = np.where(leap & (doy == 59), -1, np.where(leap & (doy > 59), doy - 1, doy))
    return (y - y[0]).astype(np.int64), cd.astype(np.int64), int(y[0]), 365


def era5_digest(T, U, V, dates):
    """sha256 over the three fields and the dates (detects truncated or corrupted files)."""
    h = hashlib.sha256()
    for a in (T, U, V):
        h.update(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    h.update(np.asarray(dates).astype("datetime64[D]").astype(np.int64).tobytes())
    return h.hexdigest()


def save_era5(path, T, U, V, dates, **meta):
    """Write the ERA5 cache: tensors T, U, V (n, 32, 64) float32, days since 1970-01-01, grid, metadata incl. checksum."""
    meta = dict(meta, sha256=era5_digest(T, U, V, dates), n_days=int(len(dates)), first_day=str(dates[0]), last_day=str(dates[-1]),
                units="T: K, U/V: m/s; latitude ascending (south to north), longitude 0..354.375 E")
    torch.save(dict(T=torch.from_numpy(np.ascontiguousarray(T, dtype=np.float32)), U=torch.from_numpy(np.ascontiguousarray(U, dtype=np.float32)),
                    V=torch.from_numpy(np.ascontiguousarray(V, dtype=np.float32)), days=torch.from_numpy(np.asarray(dates).astype("datetime64[D]").astype(np.int64)),
                    lat=torch.from_numpy(sp.lat_deg.copy()), lon=torch.from_numpy(sp.lon_deg.copy()), meta=meta), path)
    return meta


def load_era5(path):
    """-> T, U, V (float32 numpy), dates (datetime64[D]), meta.  Reads the .pt cache or the v1 .npz file."""
    if path.endswith(".npz"):
        d = np.load(path)
        meta = dict(lat=d["lat"] if "lat" in d.files else None, lon=d["lon"] if "lon" in d.files else None, source="v1 npz")
        return d["T"], d["U"], d["V"], d["dates"].astype("datetime64[D]"), meta
    d = torch.load(path, map_location="cpu", weights_only=True)
    T, U, V = (d[k].numpy() for k in ("T", "U", "V"))
    dates = d["days"].numpy().astype("datetime64[D]")
    meta = dict(d.get("meta", {}), lat=d["lat"].numpy(), lon=d["lon"].numpy())
    if "sha256" in meta and era5_digest(T, U, V, dates) != meta["sha256"]:
        raise SystemExit(f"{path}: checksum mismatch (file corrupted or edited) -- delete it and fetch again")
    return T, U, V, dates, meta


def validate_era5(T, U, V, dates, lat=None, lon=None, geo=True):
    """Raise SystemExit with a precise message if the fields cannot be what the pipeline assumes.  geo=True also tests
    the physical orientation of the DATA (not just the coordinate arrays) with three climatological facts."""
    def bad(msg):
        raise SystemExit("ERA5 validation failed: " + msg)
    n = len(dates)
    if not (T.shape == U.shape == V.shape == (n, sp.H, sp.W)):
        bad(f"expected T, U, V of shape ({n}, 32, 64), got {T.shape}, {U.shape}, {V.shape}")
    for nm, a in (("T", T), ("U", U), ("V", V)):
        if not np.isfinite(a).all():
            bad(f"{nm} contains {int((~np.isfinite(a)).sum())} NaN/inf values")
    if lat is not None and not np.allclose(lat, sp.lat_deg, atol=1e-3):
        bad(f"latitude must be ascending -87.1875 ... 87.1875 (south to north); got {np.asarray(lat)[:2]} ... {np.asarray(lat)[-2:]}")
    if lon is not None and not np.allclose(lon, sp.lon_deg, atol=1e-3):
        bad(f"longitude must be 0 ... 354.375 E; got {np.asarray(lon)[:2]} ... {np.asarray(lon)[-2:]}")
    d = np.asarray(dates).astype("datetime64[D]")
    if not np.all(np.diff(d).astype(int) == 1):
        bad("days are not consecutive (gap or duplicate)")
    if str(d[0])[5:] != "01-01" or str(d[-1])[5:] != "12-31":
        bad(f"the record must consist of whole calendar years, got {d[0]} ... {d[-1]}")
    tmean = float((sp.area * T.mean(0)).sum())
    if not (170.0 < float(T.min()) and float(T.max()) < 345.0 and 270.0 < tmean < 300.0):
        hint = " -- looks like degrees Celsius" if -90.0 < float(T.min()) and tmean < 60.0 else ""
        bad(f"T must be 2 m temperature in kelvin: min {T.min():.1f}, max {T.max():.1f}, area-mean {tmean:.1f}{hint}")
    for nm, a in (("U", U), ("V", V)):
        if float(np.abs(a).max()) > 75.0 or not (0.3 < float(np.abs(a).mean()) < 20.0):
            bad(f"{nm} must be a 10 m wind component in m/s: max |.| {np.abs(a).max():.1f}, mean |.| {np.abs(a).mean():.2f}")
    if geo:
        Tm = T.mean(0)
        if not Tm[0].mean() < Tm[-1].mean() - 5.0:
            bad(f"row 0 must be the Antarctic end: mean T {Tm[0].mean():.1f} K at row 0 vs {Tm[-1].mean():.1f} K at row 31 -- the data are stored north to south "
                "(this would flip the sign of d/dlat and mis-assign the cos(lat) weights)")
        month = d.astype("datetime64[M]").astype(int) % 12
        i60 = int(np.argmin(np.abs(sp.lat_deg - 59.0)))
        jul, jan = T[month == 6, i60].mean(), T[month == 0, i60].mean()
        if not jul > jan + 5.0:
            bad(f"at {sp.lat_deg[i60]:.1f} N July must be warmer than January ({jul:.1f} vs {jan:.1f} K) -- latitude orientation or dates are wrong")
        i31 = int(np.argmin(np.abs(sp.lat_deg - 30.9)))
        tib, sah = Tm[i31, 16], Tm[i31, 0:2].mean()                      # 90 E (Tibetan Plateau) vs 0-5.6 E (Sahara)
        if not tib < sah - 8.0:
            bad(f"at {sp.lat_deg[i31]:.1f} N the cell at 90 E (Tibetan Plateau) must be much colder than 0-6 E (Sahara): {tib:.1f} vs {sah:.1f} K "
                "-- longitude is shifted or reversed (expected 0 ... 354.375 E, eastward)")
    return dict(n_days=n, first_day=str(d[0]), last_day=str(d[-1]), T_min=float(T.min()), T_max=float(T.max()), T_area_mean=tmean,
                U_absmax=float(np.abs(U).max()), V_absmax=float(np.abs(V).max()))


def load_raw():
    """-> T, U, V (n, H, W) float32 [K, m/s, m/s], dates (datetime64[D] or None), meta, tier name."""
    mode = C.data
    if mode == "auto":
        mode = "era5" if (os.path.exists(C.era5_file) or os.path.exists(C.era5_legacy)) else "synthetic"
        if mode == "synthetic":
            print("[data] " + "!" * 20 + f" NO ERA5 FILE ({C.era5_file}) -> using the SYNTHETIC tier 2 generator " + "!" * 20, flush=True)
    if mode == "era5":
        path = C.era5_file if os.path.exists(C.era5_file) else (C.era5_legacy if os.path.exists(C.era5_legacy) else None)
        if path is None:
            raise SystemExit(f"data=era5 but {C.era5_file} does not exist.\n  Build it:  bash scripts/fetch_era5.sh   (= python src/fetch_era5_wb2.py)\n"
                             f"  (or run without --require_era5 / with --set data=synthetic to use the synthetic tier)")
        T, U, V, dates, meta = load_era5(path)
        yr = dates.astype("datetime64[Y]").astype(int) + 1970
        keep = (yr >= C.era5_first) & (yr <= C.era5_last)
        assert keep.any(), f"the ERA5 file holds {dates[0]} ... {dates[-1]}, nothing in {C.era5_first}-{C.era5_last}"
        T, U, V, dates = (np.ascontiguousarray(a[keep]) for a in (T, U, V, dates))
        validate_era5(T, U, V, dates, meta.get("lat"), meta.get("lon"), geo=not meta.get("synthetic", False))
        assert int(str(dates[0])[:4]) == C.era5_first and int(str(dates[-1])[:4]) == C.era5_last, \
            f"the ERA5 file covers {dates[0]} ... {dates[-1]} but the split needs {C.era5_first}-{C.era5_last}"
        return T, U, V, dates, {}, "tier1_era5_weatherbench"
    import datagen
    if mode == "synthetic":
        assert C.year_len == 365 and abs(C.p_year - 365.25) < 1e-9, "the synthetic generator has 365-day years and a 365.25-day annual cycle (year_len / p_year must not be changed for this tier)"
        f = os.path.join(C.dir_data, f"synthetic_{C.n_years}y.npz")
        if not os.path.exists(f):
            print(f"[data] generating the synthetic atmosphere ({C.n_years} years) ...", flush=True)
            T, U, V, meta = datagen.generate(n_years=C.n_years)
            np.savez(f, T=T, U=U, V=V, **meta)
        d = np.load(f)
        return d["T"], d["U"], d["V"], None, {k: d[k] for k in ("I_nh", "I_sh", "regime", "land")}, "tier2_synthetic_generator"
    if mode == "dummy":
        T, U, V, meta = datagen.dummy(C.n_years * C.year_len, C.p_year)
        return T, U, V, None, meta, "tier0_dummy_smoke_only"
    raise SystemExit(f"unknown data tier '{mode}'")


def prepare(verbose=True):
    mkdirs()
    T, U, V, dates, meta, tier = load_raw()
    n = T.shape[0]
    t = np.arange(n, dtype=np.float64)
    year, caldate, base_year, ncal = calendar(n, dates)
    n_years = int(year.max()) + 1
    if dates is None:
        n_tr_y, n_va_y = C.train_years, C.val_years
    else:
        n_tr_y, n_va_y = C.era5_train_end - base_year + 1, C.era5_val_end - C.era5_train_end
    assert n_tr_y >= 2 and n_va_y >= 1 and n_tr_y + n_va_y < n_years, "need >= 2 training years, >= 1 validation year and >= 1 test year"
    n_tr, n_va_end = int(np.searchsorted(year, n_tr_y)), int(np.searchsorted(year, n_tr_y + n_va_y))
    splits = {"train": (0, n_tr), "val": (n_tr, n_va_end), "test": (n_va_end, n)}
    day_at = -np.ones((n_years, ncal), dtype=np.int64)            # (year index, calendar date) -> day index
    ok = caldate >= 0
    day_at[year[ok], caldate[ok]] = np.arange(n)[ok]
    tr = slice(0, n_tr)
    w = sp.area

    # --- mu(x), S_ref(x,t): annual harmonic regression per location, train only ---
    X1 = harm_basis(t, 1)
    beta = np.linalg.lstsq(X1[tr], T[tr].reshape(n_tr, -1).astype(np.float64), rcond=None)[0]      # (3, HW)
    mu = beta[0].reshape(sp.H, sp.W); a1 = beta[1].reshape(sp.H, sp.W); b1 = beta[2].reshape(sp.H, sp.W)
    Sref = (X1[:, 1:] @ beta[1:]).reshape(n, sp.H, sp.W)
    A = T - mu - Sref

    # --- area-weighted channel statistics, train only ---
    def wstat(x):
        m = float((w * x[tr].mean(0)).sum())
        s = float(np.sqrt((w * ((x[tr] - m) ** 2).mean(0)).sum()))
        return m, s
    mu_T, sig_T = wstat(T); mu_u, _ = wstat(U); mu_v, _ = wstat(V)
    sig_A = float(np.sqrt((w * (A[tr] ** 2).mean(0)).sum()))
    sig_S = float(np.sqrt((w * (Sref[tr] ** 2).mean(0)).sum()))

    # --- smooth daily climatology (3 harmonics), train only: used for ACC anomalies and as the wind reference state ---
    X3 = harm_basis(t, 3)
    clim_coef = np.stack([np.linalg.lstsq(X3[tr], x[tr].reshape(n_tr, -1).astype(np.float64), rcond=None)[0] for x in (T, U, V)])  # (3,7,HW)
    # wind channels are standardised as anomalies from this climatology (location-wise mean removed, one global scale)
    sig_u = float(np.sqrt((w * ((U[tr] - clim_eval(clim_coef[1], t[tr])) ** 2).mean(0)).sum()))
    sig_v = float(np.sqrt((w * ((V[tr] - clim_eval(clim_coef[2], t[tr])) ** 2).mean(0)).sum()))

    # --- coupled advection-diffusion prior: fit kappa, 1/tau_r and harmonic forcing Q(x,t), train only ---
    Tt = torch.as_tensor(T[tr], dtype=torch.float64); Ut = torch.as_tensor(U[tr], dtype=torch.float64); Vt = torch.as_tensor(V[tr], dtype=torch.float64)
    gx, gy = sp.grad_h(Tt)
    adv = ((Ut * gx + Vt * gy) * sp.DAY).numpy()                 # K/day
    del gx, gy, Ut, Vt
    lap = (sp.lap_s2(Tt) * sp.DAY).numpy()                       # K/day per (m^2/s)
    del Tt
    dTdt = np.diff(T[tr].astype(np.float64), axis=0)             # K/day
    advm = 0.5 * (adv[1:] + adv[:-1]); lapm = 0.5 * (lap[1:] + lap[:-1]); Am = 0.5 * (A[tr][1:] + A[tr][:-1]).astype(np.float64)
    del adv, lap
    tm = t[tr][:-1] + 0.5
    Xh = harm_basis(tm, 1); Xp = np.linalg.pinv(Xh)
    proj = lambda M: M - Xh @ (Xp @ M)                           # removes the per-location annual harmonics (no n x n projector)
    y = proj((dTdt + advm).reshape(len(tm), -1)); x1 = proj(lapm.reshape(len(tm), -1)); x2 = proj((-Am).reshape(len(tm), -1))
    ws = sp.w_safe.reshape(-1)
    G = np.array([[(ws * (x1 * x1).sum(0)).sum(), (ws * (x1 * x2).sum(0)).sum()], [(ws * (x1 * x2).sum(0)).sum(), (ws * (x2 * x2).sum(0)).sum()]])
    rhs = np.array([(ws * (x1 * y).sum(0)).sum(), (ws * (x2 * y).sum(0)).sum()])
    kappa, inv_tau = np.linalg.solve(G, rhs)
    kappa, inv_tau = max(kappa, 0.0), max(inv_tau, 0.0)          # physically admissible values only
    del y, x1, x2
    resid_target = (dTdt + advm - kappa * lapm + inv_tau * Am).reshape(len(tm), -1)
    q = np.linalg.lstsq(Xh, resid_target, rcond=None)[0]         # (3, HW): q0 + q1 sin + q2 cos
    R = resid_target - Xh @ q
    sig_st = float(np.sqrt((ws * (R ** 2).mean(0)).sum()))
    # reference magnitude: how much of the de-seasonalised tendency does the prior explain on truth?
    dT_ds = proj(dTdt.reshape(len(tm), -1))
    sig_dTdt = float(np.sqrt((ws * (dT_ds ** 2).mean(0)).sum()))
    del R, resid_target, dT_ds, dTdt, advm, lapm, Am

    # --- characteristic scales for spatial structure losses (anomaly gradients / Laplacians), train only ---
    def gl_scale(x):
        xt = torch.as_tensor(x[tr][::3], dtype=torch.float64)
        gx_, gy_ = sp.grad_h(xt); lp = sp.lap_s2(xt)
        sg = float(np.sqrt((sp.w_safe * (gx_ ** 2 + gy_ ** 2).mean(0).numpy()).sum()))
        sl = float(np.sqrt((sp.w_safe * (lp ** 2).mean(0).numpy()).sum()))
        return sg, sl
    sg_A, sl_A = gl_scale(A); sg_u, sl_u = gl_scale(U - clim_eval(clim_coef[1], t)); sg_v, sl_v = gl_scale(V - clim_eval(clim_coef[2], t))
    sig_temp = float(C.omega ** 2 * sig_S)                        # K/day^2: size of each term of the harmonic residual on S_ref

    fields = np.stack([T, U, V], axis=1).astype(np.float32)
    np.save(os.path.join(C.dir_prep, "fields.npy"), fields)
    np.savez(os.path.join(C.dir_prep, "prep.npz"), mu=mu, a1=a1, b1=b1, clim_coef=clim_coef, q=q.reshape(3, sp.H, sp.W),
             year=year, caldate=caldate, day_at=day_at, **{k: v for k, v in meta.items()})
    stats = dict(tier=tier, n_days=int(n), splits=splits, n_years=n_years, n_train_years=int(n_tr_y), n_val_years=int(n_va_y), base_year=base_year, ncal=int(ncal),
                 first_day=str(dates[0]) if dates is not None else None, last_day=str(dates[-1]) if dates is not None else None, p_year=C.p_year,
                 mu_T=mu_T, sig_T=sig_T, sig_A=sig_A, sig_S=sig_S, mu_u=mu_u, sig_u=sig_u, mu_v=mu_v, sig_v=sig_v,
                 kappa=float(kappa), inv_tau=float(inv_tau), tau_r_days=float(1 / inv_tau) if inv_tau > 0 else None, sig_st=sig_st, sig_dTdt_deseason=sig_dTdt,
                 prior_explained_var=float(1 - sig_st ** 2 / sig_dTdt ** 2), sig_grad=[sg_A, sg_u, sg_v], sig_lap=[sl_A, sl_u, sl_v], sig_temp=sig_temp,
                 seasonal_amp_areamean=float((w * np.sqrt(a1 ** 2 + b1 ** 2)).sum()))
    json.dump(stats, open(os.path.join(C.dir_prep, "stats.json"), "w"), indent=1)
    if verbose:
        print(f"[data] DATA TIER EXECUTED: {tier}   days {n}  years {n_years} (train {n_tr_y} / val {n_va_y} / test {n_years - n_tr_y - n_va_y})", flush=True)
    return stats


def clim_eval(coef, t):
    """coef: (7, HW) harmonic coefficients; t: (n,) absolute day index -> (n, H, W)."""
    return (harm_basis(np.asarray(t, dtype=np.float64), 3) @ coef).reshape(len(t), sp.H, sp.W)


class Prep:
    """Read-only access to preprocessed data and train-only statistics (numpy, CPU)."""

    def __init__(self):
        self.stats = json.load(open(os.path.join(C.dir_prep, "stats.json")))
        z = np.load(os.path.join(C.dir_prep, "prep.npz"))
        self.fields = np.load(os.path.join(C.dir_prep, "fields.npy"), mmap_mode="r")      # (N,3,H,W): T [K], u, v [m/s]
        self.mu, self.a1, self.b1, self.clim_coef, self.q = z["mu"], z["a1"], z["b1"], z["clim_coef"], z["q"]
        self.year, self.caldate, self.day_at = z["year"], z["caldate"], z["day_at"]
        self.meta = {k: z[k] for k in z.files if k in ("I_nh", "I_sh", "regime", "land")}
        self._scalars()

    def _scalars(self):
        s = self.stats
        self.sig_A, self.mu_T, self.sig_T = s["sig_A"], s["mu_T"], s["sig_T"]
        self.sig_w = np.array([s["sig_u"], s["sig_v"]], np.float32)
        self.n = s["n_days"]
        self.train_years = np.arange(s["n_train_years"])

    def same_date(self, t, y):
        """Day index of the calendar date of day(s) t in year index y (29 Feb -> 28 Feb); -1 if that day is not in the record."""
        cd = self.caldate[np.asarray(t)]
        cd = np.where(cd < 0, 58, cd)
        return self.day_at[np.asarray(y), cd]

    def sref(self, t):
        t = np.asarray(t, dtype=np.float64)
        return (np.sin(C.omega * t)[..., None, None] * self.a1 + np.cos(C.omega * t)[..., None, None] * self.b1).astype(np.float32)

    def clim(self, t, ch=0):
        t = np.asarray(t, dtype=np.float64)
        return clim_eval(self.clim_coef[ch], t.reshape(-1)).reshape(t.shape + (sp.H, sp.W)).astype(np.float32)

    def windows(self, split, stride=1):
        a, b = self.stats["splits"][split]
        return np.arange(a + C.l_ctx - 1, b - C.k_hor, stride)    # init day t: context t-L+1..t and targets t+1..t+K stay inside the split

    def wind_anom(self, f, t):
        """Standardised wind anomalies (u, v) w.r.t. the train climatology for fields f (..., 3, H, W) at days t."""
        return (f[..., 1, :, :] - self.clim(t, 1)) / self.sig_w[0], (f[..., 2, :, :] - self.clim(t, 2)) / self.sig_w[1]

    def enc_inputs(self, t):
        """Encoder input frames for day indices t (any shape) -> (..., 4, H, W): [T std, A/sig_A, u', v']."""
        t = np.asarray(t)
        f = self.fields[t.reshape(-1)].reshape(t.shape + (3, sp.H, sp.W))
        A = f[..., 0, :, :] - self.mu - self.sref(t)
        ua, va = self.wind_anom(f, t)
        return np.stack([(f[..., 0, :, :] - self.mu_T) / self.sig_T, A / self.sig_A, ua, va], axis=-3).astype(np.float32)


class DeviceData:
    """All normalised frames resident on the compute device, so that batches are assembled by indexing on the device:
         X[t] = [ (T - mu_T)/sig_T ,  (T - mu - S_ref)/sig_A ,  u' ,  v' ]          shape (n_days, 4, H, W), float32
    (527 MB for 44 years of ERA5).  Channels 1:4 are also the normalised prediction targets."""

    def __init__(self, prep, device, X=None):
        self.device = torch.device(device)
        if X is None:
            X = torch.empty(prep.n, 4, sp.H, sp.W)
            for a in range(0, prep.n, 1024):
                X[a:a + 1024] = torch.from_numpy(prep.enc_inputs(np.arange(a, min(a + 1024, prep.n))))
        self.X = X.to(self.device)

    def idx(self, t):
        return torch.as_tensor(np.asarray(t), dtype=torch.long, device=self.device)


if __name__ == "__main__":
    from config import banner
    banner("data")
    st = prepare()
    print(json.dumps({k: v for k, v in st.items()}, indent=1))
    p = Prep()
    for sname in ("train", "val", "test"):
        wdw = p.windows(sname)
        a, b = p.stats["splits"][sname]
        assert len(wdw) > 0 and wdw.min() - C.l_ctx + 1 >= a and wdw.max() + C.k_hor <= b - 1, "window crosses a split boundary"
        print(f"{sname}: days [{a},{b})  valid inits {len(wdw)}  ({wdw.min()}..{wdw.max()})")
