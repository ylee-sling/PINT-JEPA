"""Spherical lat-lon grid, area weights and exact spherical differential operators.

Grid: 5.625 deg, 32 x 64 (WeatherBench layout), lat = -87.1875 ... 87.1875, lon = 0 ... 354.375.

Operators (PINT-JEPA preprint Eqs. 45, 47), all in SI units (metres):
    grad_h u  = [ 1/(R cos phi) du/dlon ,  1/R du/dphi ]
    lap_S2 u  = 1/(R^2 cos phi) d/dphi( cos phi du/dphi ) + 1/(R^2 cos^2 phi) d2u/dlon2

Polar handling ("safe polar handling"):
  * longitude is periodic (torch.roll);
  * d/dphi at the two polar rows uses the cross-pole neighbour (same latitude, lon + 180 deg);
  * the Laplace-Beltrami meridional term is written in flux form on half-latitudes, where
    cos(+-90 deg) = 0 closes the pole exactly (no ghost cells needed);
  * derivative-based *losses and diagnostics* use `w_safe`, the area weight multiplied by a smooth
    taper that goes to zero polewards of 80 deg.  The 1/cos(phi) metric factors are exact, but at
    87.2 deg the zonal grid spacing is 30 km, so un-tapered zonal derivatives there are pure
    grid noise amplified ~400x.

Precision: the operators work on torch tensors of shape (..., H, W) on any device.  Inputs in bfloat16 / float16 are
promoted to float32 first (derivatives never run in reduced precision); float64 inputs stay float64.
"""
import numpy as np
import torch

R_EARTH = 6.371e6
H, W = 32, 64
DLAT = np.deg2rad(5.625)
DLON = np.deg2rad(5.625)
DAY = 86400.0

lat_deg = -87.1875 + 5.625 * np.arange(H)
lon_deg = 5.625 * np.arange(W)
lat = np.deg2rad(lat_deg)
lon = np.deg2rad(lon_deg)
coslat = np.cos(lat)

# area weights a_i ~ cos(phi_i), normalised to sum to one over the H x W grid (preprint Eq. 32 / 81)
area = np.repeat(coslat[:, None], W, axis=1)
area = area / area.sum()

# polar-safe weights for derivative-based terms
_ramp = np.clip((np.abs(lat_deg) - 62.0) / (80.0 - 62.0), 0.0, 1.0)
taper = 0.5 * (1.0 + np.cos(np.pi * _ramp))          # 1 below 62 deg, 0 at/above 80 deg
w_safe = area * taper[:, None]
w_safe = w_safe / w_safe.sum()

_coslat_half = np.cos(np.deg2rad(-90.0 + 5.625 * np.arange(H + 1)))   # cos at half latitudes, incl. poles
_coslat_half[0] = 0.0
_coslat_half[-1] = 0.0

_CONST = dict(coslat=coslat[:, None], coslat_half=_coslat_half, area=area, w_safe=w_safe)
_cache = {}
_LOWP = (torch.bfloat16, torch.float16)


def const(name, ref):
    """Grid constant as a tensor with the dtype / device of `ref` (cached, so no host-to-device copy per call)."""
    key = (name, ref.dtype, ref.device)
    if key not in _cache:
        _cache[key] = torch.as_tensor(_CONST[name], dtype=ref.dtype, device=ref.device)
    return _cache[key]


def _hp(u):
    return u.float() if u.dtype in _LOWP else u


def ddlon(u):
    """Centred d/dlon (per radian), periodic."""
    u = _hp(u)
    return (torch.roll(u, -1, dims=-1) - torch.roll(u, 1, dims=-1)) / (2.0 * DLON)


def ddlat(u):
    """Centred d/dphi (per radian) with cross-pole stencil at the polar rows."""
    u = _hp(u)
    north = torch.cat([u[..., 1:, :], torch.roll(u[..., -1:, :], W // 2, dims=-1)], dim=-2)
    south = torch.cat([torch.roll(u[..., :1, :], W // 2, dims=-1), u[..., :-1, :]], dim=-2)
    return (north - south) / (2.0 * DLAT)


def grad_h(u):
    """Horizontal gradient (zonal, meridional) in [u-units / m]."""
    u = _hp(u)
    c = const("coslat", u)
    gx = ddlon(u) / (R_EARTH * c)
    gy = ddlat(u) / R_EARTH
    return gx, gy


def lap_s2(u):
    """Laplace-Beltrami operator in [u-units / m^2]."""
    u = _hp(u)
    c = const("coslat", u)
    ch = const("coslat_half", u)
    d2lon = (torch.roll(u, -1, dims=-1) - 2.0 * u + torch.roll(u, 1, dims=-1)) / DLON ** 2
    du = u[..., 1:, :] - u[..., :-1, :]                              # differences across interior half-lats
    flux = du * ch[1:-1, None]
    zero = torch.zeros_like(u[..., :1, :])
    flux = torch.cat([zero, flux, zero], dim=-2)                    # flux at half-lats 0..H (poles = 0)
    mer = (flux[..., 1:, :] - flux[..., :-1, :]) / (DLAT ** 2 * c)
    return (mer + d2lon / c ** 2) / R_EARTH ** 2


def np_op(fn, x):
    out = fn(torch.as_tensor(np.asarray(x), dtype=torch.float64))
    if isinstance(out, tuple):
        return tuple(o.numpy() for o in out)
    return out.numpy()


def self_test(verbose=True):
    """Unit tests against analytic spherical harmonics; returns the relative errors."""
    LAT, LON = np.meshgrid(lat, lon, indexing="ij")
    # Y_1^0 ~ sin(phi): lap = -2/R^2 sin(phi);  Y_2^2 ~ cos^2(phi) cos(2 lon): lap = -6/R^2 f
    f1 = np.sin(LAT)
    f2 = np.cos(LAT) ** 2 * np.cos(2 * LON)
    l1 = np_op(lap_s2, f1) * R_EARTH ** 2
    l2 = np_op(lap_s2, f2) * R_EARTH ** 2
    e1 = np.sqrt((area * (l1 + 2 * f1) ** 2).sum()) / np.sqrt((area * (2 * f1) ** 2).sum())
    e2 = np.sqrt((area * (l2 + 6 * f2) ** 2).sum()) / np.sqrt((area * (6 * f2) ** 2).sum())
    gx, gy = np_op(grad_h, f2)
    gx_true = -2 * np.cos(LAT) * np.sin(2 * LON) / R_EARTH
    gy_true = -2 * np.cos(LAT) * np.sin(LAT) * np.cos(2 * LON) / R_EARTH
    eg = np.sqrt((area * ((gx - gx_true) ** 2 + (gy - gy_true) ** 2)).sum()) / np.sqrt((area * (gx_true ** 2 + gy_true ** 2)).sum())
    # global integral of the Laplacian must vanish (flux form closes the poles)
    integ = abs((area * np_op(lap_s2, np.random.default_rng(0).normal(size=(H, W))) * R_EARTH ** 2).sum())
    # reduced-precision inputs must come back as float32
    low = lap_s2(torch.zeros(2, H, W, dtype=torch.bfloat16))
    assert low.dtype == torch.float32, "derivatives must be promoted to float32"
    assert e1 < 0.01 and e2 < 0.02 and eg < 0.02 and integ < 1e-9
    if verbose:
        print(f"sphere operators: rel. err lap(Y10)={e1:.4f} lap(Y22)={e2:.4f} grad(Y22)={eg:.4f}  |integral(lap)|={integ:.1e}  bf16 input -> {low.dtype}")
    return e1, e2, eg


if __name__ == "__main__":
    self_test()
