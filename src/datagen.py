"""Tier-2 data: Multi-Year Spherical Atmospheric Benchmark Generator (used when no ERA5 file is present).

Produces daily-mean T2m [K], u10, v10 [m/s] on the 5.625 deg 32 x 64 grid.  NOT ERA5 -- a controlled
synthetic atmosphere whose ingredients mirror the structure the Block-Flow note cares about:

 (i)   latitude/land-sea dependent climatology mu(x) and an annual harmonic cycle S(x,t) (plus a weak
       semi-annual harmonic, so that the single-harmonic S_ref of the preprint is an *imperfect* reference);
 (ii)  synoptic Rossby-wave packets (zonal wavenumbers 3-8, two storm-track bands per hemisphere, complex
       OU amplitudes with dispersive eastward phase speeds) that advect temperature through a prognostic
       advection-diffusion-relaxation equation integrated with a semi-Lagrangian scheme at 6-h steps;
 (iii) inter-annual variability: a slow index I(t) (quasi-biennial year-to-year sign + 120-day OU) that tilts the
       planetary-wave regime odds, so the same calendar date is cold-surge dominated (NW flow over East Asia)
       in some winters and warm-southerly dominated in others; plus slow "SST-like" thermal forcing modes;
 (iv)  stochastic multi-day regime branching: a 4-state Markov chain per hemisphere (zonal / East-Asian trough /
       East-Asian ridge / wave-1 block) with ~8-day residence times sets the planetary-wave targets.

Anomaly equation (A = T - T_clim, V = full wind, v' = wave wind, i.e. V minus the zonal background jet):
    dA/dt = -V.grad(A) - v'.grad(T_clim) + kappa lap(A) - A/tau_r(x) + F_slow(x,t) + c_sub z'(x,t) + eta
so the preprint's effective advection-diffusion prior (Eq. 51) is *partially* valid: the forcing contains
unresolved terms (F_slow, subsidence heating, noise) and daily averaging removes sub-daily transport.
Winds are kinematic (no thermal feedback on the flow) -- a stated limitation of this benchmark.
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import sphere as sp

H, W = sp.H, sp.W
P_YEAR = 365.25
OMEGA = 2 * np.pi / P_YEAR


def _box(latd, lond, lat0, lat1, lon0, lon1, s=4.0):
    LAT, LON = np.meshgrid(latd, lond, indexing="ij")
    lonc, half = 0.5 * (lon0 + lon1), 0.5 * (lon1 - lon0)
    d = (LON - lonc + 180.0) % 360.0 - 180.0
    fx = 0.5 * (np.tanh((d + half) / s) - np.tanh((d - half) / s))
    fy = 0.5 * (np.tanh((LAT - lat0) / s) - np.tanh((LAT - lat1) / s))
    return fx * fy


def static_fields():
    latd, lond = sp.lat_deg, sp.lon_deg
    LAT, LON = np.meshgrid(sp.lat, sp.lon, indexing="ij")
    land = (_box(latd, lond, 12, 76, -8, 142) + _box(latd, lond, 14, 72, 236, 298) + _box(latd, lond, -34, 34, -14, 46)
            + _box(latd, lond, -54, 10, 282, 322) + _box(latd, lond, -38, -12, 114, 152) + _box(latd, lond, 60, 84, 300, 338)
            + _box(latd, lond, -91, -68, 0, 360, s=3.0))
    land = np.clip(land, 0, 1)
    s2 = np.sin(LAT) ** 2
    mu = 300.5 - 48.0 * s2 - 5.0 * land * s2 * (LAT > 0) - 16.0 * _box(latd, lond, -91, -70, 0, 360, s=3.0) \
        - 8.0 * _box(latd, lond, 62, 84, 300, 338) + 3.0 * np.cos(LON - np.deg2rad(350)) * np.exp(-((latd[:, None] - 50) / 15) ** 2)
    mu = gaussian_filter(mu, [0.6, 0.6], mode=["nearest", "wrap"])
    amp = (1.5 + 5.0 * np.abs(np.sin(LAT))) * (1 - land) + (3.0 + 22.0 * np.abs(np.sin(LAT)) ** 1.2) * land
    amp = gaussian_filter(amp, [0.8, 0.8], mode=["nearest", "wrap"])
    lag = gaussian_filter(60.0 * (1 - land) + 28.0 * land, [0.8, 0.8], mode=["nearest", "wrap"])   # days after solstice
    hemi = np.tanh(latd[:, None] / 12.0) * np.ones_like(LON)
    # T_clim = mu + c1 cos(w d) + s1 sin(w d) + c2 cos(2 w d) + s2 sin(2 w d),  d = day index (0 = Jan 1)
    ph1 = OMEGA * (lag - 10.0)
    c1, s1 = -amp * hemi * np.cos(ph1), -amp * hemi * np.sin(ph1)
    a2 = 1.0 * np.cos(LAT) ** 2 + 0.08 * amp
    c2, s2h = a2 * np.cos(2 * OMEGA * 80.0), a2 * np.sin(2 * OMEGA * 80.0)
    tau_r = gaussian_filter(9.0 * (1 - land) + 4.5 * land, [0.8, 0.8], mode=["nearest", "wrap"])  # days
    return dict(land=land, mu=mu, c1=c1, s1=s1, c2=c2, s2=s2h, tau_r=tau_r)


def _wave_basis(bands, ks):
    """u, v basis fields for psi = Re[c e^{ik lon}] G(phi); returns arrays (n, H, W) for real and imag parts of c."""
    phi, lam = sp.lat[:, None], sp.lon[None, :]
    Bu_r, Bu_i, Bv_r, Bv_i, Bz_r, Bz_i = [], [], [], [], [], []
    for (phi0, sig) in bands:
        p0, sg = np.deg2rad(phi0), np.deg2rad(sig)
        G = np.exp(-0.5 * ((phi - p0) / sg) ** 2)
        dG = -(phi - p0) / sg ** 2 * G
        for k in ks:
            ck, sk = np.cos(k * lam), np.sin(k * lam)
            Bu_r.append(-dG * ck / sp.R_EARTH); Bu_i.append(dG * sk / sp.R_EARTH)
            Bv_r.append(-k * G * sk / (sp.R_EARTH * np.cos(phi))); Bv_i.append(-k * G * ck / (sp.R_EARTH * np.cos(phi)))
            Bz_r.append(G * ck); Bz_i.append(-G * sk)
    tp = sp.taper[:, None]                               # winds vanish smoothly polewards of 80 deg (pole-safe)
    f = lambda L: np.stack([np.broadcast_to(a * tp, (H, W)) for a in L]).reshape(len(L), -1)
    return f(Bu_r), f(Bu_i), f(Bv_r), f(Bv_i), f(Bz_r), f(Bz_i)


def generate(n_years=18, seed=7, substeps=4, verbose=True):
    rng = np.random.default_rng(seed)
    st = static_fields()
    n_days = n_years * 365
    dt = sp.DAY / substeps
    dtd = 1.0 / substeps                                   # in days
    phi = sp.lat[:, None]
    cosp = np.cos(phi)

    # ---- climatology gradients (coefficient maps) ----
    coef = np.stack([st["mu"], st["c1"], st["s1"], st["c2"], st["s2"]])           # (5,H,W)
    gx, gy = sp.np_op(sp.grad_h, coef)
    polar = sp.taper[:, None]
    gx, gy = gx * polar, gy * polar

    # ---- synoptic waves: 2 bands / hemisphere, k = 3..8 ----
    ks = np.arange(3, 9)
    bands = [(40, 10), (54, 10), (-42, 10), (-55, 10)]
    nb, nk = len(bands), len(ks)
    Su_r, Su_i, Sv_r, Sv_i, _, _ = _wave_basis(bands, ks)
    c_lon = np.deg2rad(np.array([4.0, 6.0, 9.0, 11.0, 12.0, 13.0]))                # eastward phase speed [rad lon / day]
    om = np.tile(ks * c_lon, nb)
    tau = np.tile(np.array([8.0, 7.0, 6.0, 5.0, 4.0, 4.0]), nb)
    sig = np.tile(np.array([1.0, 1.0, 1.0, 0.8, 0.6, 0.45]), nb) * 3.3e6            # m^2/s
    sig = sig * np.repeat(np.array([1.0, 0.7, 1.0, 0.7]), nk)                         # weaker poleward band
    hemi_w = np.repeat(np.array([1, 1, -1, -1]), nk)                                 # +1 NH, -1 SH
    cw = (rng.normal(size=nb * nk) + 1j * rng.normal(size=nb * nk)) * sig / np.sqrt(2)
    decay = np.exp(-dtd / tau - 1j * om * dtd)
    kick = np.sqrt(1 - np.exp(-2 * dtd / tau)) * sig / np.sqrt(2)

    # ---- planetary waves with regimes: m = 1..3, one band / hemisphere ----
    ms = np.arange(1, 4)
    pb = [(48, 14), (-50, 14)]
    Pu_r, Pu_i, Pv_r, Pv_i, Pz_r, Pz_i = _wave_basis(pb, ms)
    A0 = 0.8e7                                                                      # m^2/s planetary-wave scale
    tro = lambda m, lon_trough, a: -a * np.exp(-1j * m * np.deg2rad(lon_trough))    # psi minimum (trough) at lon_trough
    targets_nh = np.array([
        [0.15 * np.exp(1j * 0.3), tro(2, 140, 0.45), tro(3, 140, 0.35)],            # 0 zonal (weak climatological troughs)
        [tro(1, 150, 0.5), tro(2, 140, 1.25), tro(3, 142, 1.0)],                    # 1 deep East-Asian trough -> NW cold surge
        [-tro(1, 150, 0.3), -tro(2, 135, 0.95), -tro(3, 140, 0.8)],                 # 2 East-Asian ridge -> southerly warm inflow
        [-tro(1, 185, 1.3), tro(2, 95, 0.5), 0.1 + 0j],                             # 3 wave-1 block over the date line
    ]) * A0
    targets_sh = np.array([
        [0.1 + 0j, tro(2, 60, 0.2), tro(3, 100, 0.3)],
        [tro(1, 240, 0.6), tro(2, 60, 0.3), tro(3, 100, 0.9)],
        [-tro(1, 240, 0.5), -tro(2, 60, 0.3), -tro(3, 110, 0.7)],
        [-tro(1, 120, 1.0), tro(2, 20, 0.4), 0.1 + 0j],
    ]) * A0 * 0.75
    b_r = np.array([0.3, 0.0, 0.0, -0.3]); c_r = np.array([0.0, 0.9, -0.9, 0.0])
    pw = np.concatenate([targets_nh[0], targets_sh[0]]).astype(complex)
    reg = np.array([0, 0])

    # ---- slow index (inter-annual) and slow thermal forcing modes ----
    def slow_index(r):
        sgn, Y = 1 if r.random() < 0.5 else -1, []
        for y in range(n_years + 2):
            Y.append(sgn * abs(r.normal(1.0, 0.35)))
            sgn = sgn if r.random() < 0.22 else -sgn                    # quasi-biennial alternation with random repeats
        Y = np.array(Y)
        d = np.arange(n_days)
        yc = (d - 197.0) / 365.0                                         # "winter-year" coordinate, switches in mid-July
        i0 = np.floor(yc).astype(int) + 1
        fr = yc - np.floor(yc)
        sm = 0.5 * (1 + np.tanh((fr - 0.5) / 0.04)) * 0 + np.clip(fr / 0.08, 0, 1)   # 30-day ramp after the switch
        base = Y[i0 - 1] * (1 - sm) + Y[i0] * sm
        ou = np.zeros(n_days); x = 0.0
        for i in range(n_days):
            x = x * np.exp(-1 / 120.0) + np.sqrt(1 - np.exp(-2 / 120.0)) * 0.45 * r.normal()
            ou[i] = x
        return base + ou
    I_nh, I_sh = slow_index(rng), slow_index(rng)

    LAT, LON = np.meshgrid(sp.lat, sp.lon, indexing="ij")
    n_modes = 6
    E = []
    for j in range(n_modes):
        m = [0, 1, 1, 2, 2, 3][j]
        lat0, w0 = rng.uniform(-55, 55), rng.uniform(18, 30)
        E.append(np.exp(-0.5 * ((sp.lat_deg[:, None] - lat0) / w0) ** 2) * np.cos(m * LON - rng.uniform(0, 2 * np.pi)))
    E = np.stack(E)
    tau_s = np.array([40.0, 60.0, 90.0, 120.0, 150.0, 200.0])
    s_mode = rng.normal(size=n_modes)
    # index-driven pattern: tropical-Pacific-like warm pool + extratropical wave train in each hemisphere
    E_I_nh = (0.9 * np.exp(-0.5 * (sp.lat_deg[:, None] / 12) ** 2) * np.exp(-0.5 * (((LON * 180 / np.pi) - 220 + 180) % 360 - 180) ** 2 / 45 ** 2)
              - 0.8 * np.exp(-0.5 * ((sp.lat_deg[:, None] - 52) / 14) ** 2) * np.cos(LON - np.deg2rad(110)))
    E_I_sh = -0.7 * np.exp(-0.5 * ((sp.lat_deg[:, None] + 50) / 14) ** 2) * np.cos(2 * LON - np.deg2rad(60))
    F_AMP = 0.14                                           # K/day per unit mode amplitude

    # background zonal jet (zonal-mean climatological wind; advects T_clim only -> absorbed in Q_clim)
    latd = sp.lat_deg[:, None]
    def u_bg(wn, ws):
        return ((5.0 + 4.0 * wn) * np.exp(-0.5 * ((latd - (47 - 5 * wn)) / 12) ** 2) + (8.0 + 2.5 * ws) * np.exp(-0.5 * ((latd + (51 - 3 * ws)) / 12) ** 2)
                - 5.0 * np.exp(-0.5 * ((latd - 15) / 9) ** 2) - 5.0 * np.exp(-0.5 * ((latd + 15) / 9) ** 2)
                - 1.5 * np.exp(-0.5 * ((latd - 76) / 7) ** 2) - 1.5 * np.exp(-0.5 * ((latd + 76) / 7) ** 2)) * np.ones((1, W))

    kappa = 8.0e5
    kfft = np.fft.rfftfreq(W, 1.0 / W)
    zon_fac = np.exp(-kappa * (kfft[None, :] ** 2) * dt / (sp.R_EARTH * cosp) ** 2)
    ch = np.cos(np.deg2rad(-90 + 5.625 * np.arange(H + 1))); ch[0] = ch[-1] = 0
    ii, jj = np.meshgrid(np.arange(H, dtype=float), np.arange(W, dtype=float), indexing="ij")

    A = np.zeros((H, W))
    T_out = np.zeros((n_days, H, W), np.float32); U_out = np.zeros_like(T_out); V_out = np.zeros_like(T_out)
    reg_out = np.zeros((n_days, 2), np.int8)
    spin = 60                                              # spin-up days (discarded)
    for day in range(-spin, n_days):
        d = max(day, 0)
        wn = 0.5 * (1 + np.cos(OMEGA * (day - 15.0))); ws = 0.5 * (1 + np.cos(OMEGA * (day - 197.0)))
        # --- regime transitions (once per day) ---
        for h, (I, wseason) in enumerate([(I_nh[d], wn), (I_sh[d], ws)]):
            r = reg[h]
            stay = 0.865 + 0.05 * np.tanh(c_r[r] * I)
            if rng.random() > stay:
                p = np.exp(b_r + c_r * I * (0.5 + 0.5 * wseason)); p[r] = 0; p /= p.sum()
                reg[h] = rng.choice(4, p=p)
        tgt = np.concatenate([targets_nh[reg[0]] * (0.45 + 0.55 * wn), targets_sh[reg[1]] * (0.5 + 0.5 * ws)])
        s_mode = s_mode * np.exp(-1 / tau_s) + np.sqrt(1 - np.exp(-2 / tau_s)) * rng.normal(size=n_modes)
        F_slow = F_AMP * (np.tensordot(s_mode, E, 1) + 0.9 * I_nh[d] * E_I_nh + 0.9 * I_sh[d] * E_I_sh)
        cd, sd = np.cos(OMEGA * day), np.sin(OMEGA * day)
        tw = np.array([1.0, cd, sd, np.cos(2 * OMEGA * day), np.sin(2 * OMEGA * day)])
        gTx, gTy = np.tensordot(tw, gx, 1), np.tensordot(tw, gy, 1)
        ub = u_bg(wn, ws)
        seas_amp = np.where(hemi_w > 0, 0.6 + 0.4 * wn, 0.6 + 0.4 * ws) * np.where(hemi_w > 0, 1 + 0.12 * I_nh[d], 1 + 0.12 * I_sh[d])
        Ts = np.zeros((H, W)); Us = np.zeros((H, W)); Vs = np.zeros((H, W))
        for _ in range(substeps):
            cw = cw * decay + kick * (rng.normal(size=cw.size) + 1j * rng.normal(size=cw.size))
            pw = pw + (tgt - pw) * (dtd / 2.5) + 0.10 * A0 * np.sqrt(dtd) * (rng.normal(size=6) + 1j * rng.normal(size=6))
            ca = cw * seas_amp
            up = (ca.real @ Su_r + ca.imag @ Su_i + pw.real @ Pu_r + pw.imag @ Pu_i).reshape(H, W)   # wave wind u'
            vp = (ca.real @ Sv_r + ca.imag @ Sv_i + pw.real @ Pv_r + pw.imag @ Pv_i).reshape(H, W)   # wave wind v'
            zp = (pw.real @ Pz_r + pw.imag @ Pz_i).reshape(H, W) / A0 * np.sign(latd)                # geopotential-like (ridge > 0)
            u, v = ub + up, vp
            # semi-Lagrangian advection of A
            jd = (jj - u * dt / (sp.R_EARTH * cosp) / sp.DLON) % W
            idd = np.clip(ii - v * dt / sp.R_EARTH / sp.DLAT, 0, H - 1)
            Ap = np.concatenate([A, A[:, :1]], axis=1)
            A = map_coordinates(Ap, [idd, jd], order=1, mode="nearest")
            # forcing terms
            eta = gaussian_filter(rng.normal(size=(H, W)), [1.2, 1.2], mode=["nearest", "wrap"]) * 3.2
            sub = (0.15 + 0.4 * np.where(latd > 0, 1 - wn, 1 - ws)) * zp
            A = A + dt * (-(up * gTx + vp * gTy)) + dtd * (F_slow + sub - A / st["tau_r"]) + np.sqrt(dtd) * 0.55 * eta
            # diffusion: exact zonal (FFT), explicit meridional flux form
            A = np.fft.irfft(np.fft.rfft(A, axis=1) * zon_fac, n=W, axis=1)
            fl = np.zeros((H + 1, W)); fl[1:-1] = (A[1:] - A[:-1]) * ch[1:-1, None]
            A = A + kappa * dt * (fl[1:] - fl[:-1]) / (sp.DLAT ** 2 * cosp * sp.R_EARTH ** 2)
            Ts += A; Us += u; Vs += v
        if day >= 0:
            T_out[day] = np.tensordot(tw, coef, 1) + Ts / substeps
            wnoise = gaussian_filter(rng.normal(size=(2, H, W)), [0, 1.0, 1.0], mode=["nearest", "nearest", "wrap"]) * 1.3
            U_out[day] = Us / substeps + wnoise[0]; V_out[day] = Vs / substeps + wnoise[1]
            reg_out[day] = reg
        if verbose and day % 1460 == 0 and day >= 0:
            print(f"  generated day {day}/{n_days}", flush=True)
    meta = dict(I_nh=I_nh.astype(np.float32), I_sh=I_sh.astype(np.float32), regime=reg_out, land=st["land"].astype(np.float32))
    return T_out, U_out, V_out, meta


def dummy(n_days, period, seed=0):
    """Tiny smooth random fields with an annual cycle of `period` days.  SMOKE TEST ONLY: no dynamics, no physical
    meaning; it exists so that every code path can be exercised in seconds."""
    rng = np.random.default_rng(seed)
    n = int(n_days)
    LAT, LON = np.meshgrid(sp.lat, sp.lon, indexing="ij")
    t = np.arange(n)[:, None, None]
    mu = 288.0 - 40.0 * np.sin(LAT) ** 2 + 2.0 * np.cos(LON)
    amp = 2.0 + 10.0 * np.abs(np.sin(LAT))
    seas = -amp * np.tanh(LAT / 0.2) * np.cos(2 * np.pi * (t - 0.05 * period) / period)
    smooth = lambda x: gaussian_filter(x, [0, 1.5, 1.5], mode=["nearest", "nearest", "wrap"])
    scale = np.array([12.0, 14.0, 10.0])[:, None, None]
    a = np.zeros((3, H, W)); out = np.zeros((n, 3, H, W), np.float32)
    for i in range(n):                                     # AR(1) in time, smooth in space
        a = 0.8 * a + 0.6 * smooth(rng.normal(size=(3, H, W))) * scale
        out[i] = a
    T = (mu + seas + out[:, 0]).astype(np.float32)
    U = (6.0 * np.cos(2 * LAT) * sp.taper[:, None] + out[:, 1]).astype(np.float32)
    V = out[:, 2].astype(np.float32)
    meta = dict(I_nh=np.zeros(n, np.float32), I_sh=np.zeros(n, np.float32), regime=np.zeros((n, 2), np.int8), land=np.zeros((H, W), np.float32))
    return T, U, V, meta


if __name__ == "__main__":
    import time, sys
    t0 = time.time()
    T, U, V, meta = generate(n_years=int(sys.argv[1]) if len(sys.argv) > 1 else 18)
    print(f"generated {T.shape} in {time.time()-t0:.1f}s ; T range {T.min():.1f}..{T.max():.1f} K ; |u| max {np.abs(U).max():.1f} |v| max {np.abs(V).max():.1f}")
