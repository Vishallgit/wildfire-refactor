"""WGS84 neighbourhoods for the released forecast selectors."""

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
EPS = 1e-12  # Areas and scalar sufficient statistics are measured in km^2.


def geodesic_distance_m(lat1, lon1, lat2, lon2):
    """Vectorised WGS84 inverse (Vincenty), intended for convergent local pairs."""
    p1, l1, p2, l2 = np.broadcast_arrays(
        *[np.asarray(x, np.float64) for x in (lat1, lon1, lat2, lon2)]
    )
    if not all(np.isfinite(x).all() for x in (p1, l1, p2, l2)):
        raise ValueError("Nonfinite geodesic coordinates")
    if np.any(np.abs(p1) >= 90) or np.any(np.abs(p2) >= 90):
        raise ValueError("This local inverse excludes the poles")
    u1 = np.arctan((1 - WGS84_F) * np.tan(np.deg2rad(p1)))
    u2 = np.arctan((1 - WGS84_F) * np.tan(np.deg2rad(p2)))
    su1, cu1, su2, cu2 = np.sin(u1), np.cos(u1), np.sin(u2), np.cos(u2)
    lon = np.deg2rad((l2 - l1 + 180) % 360 - 180)
    lam = lon.copy()
    same = (p1 == p2) & (lon == 0)
    for _ in range(100):
        sl, cl = np.sin(lam), np.cos(lam)
        ss = np.sqrt((cu2 * sl) ** 2 + (cu1 * su2 - su1 * cu2 * cl) ** 2)
        cs = su1 * su2 + cu1 * cu2 * cl
        sigma = np.arctan2(ss, cs)
        sa = np.divide(cu1 * cu2 * sl, ss, out=np.zeros_like(ss), where=ss != 0)
        ca2 = 1 - sa**2
        c2sm = cs - np.divide(
            2 * su1 * su2, ca2, out=np.zeros_like(cs), where=ca2 > 1e-24
        )
        c = WGS84_F / 16 * ca2 * (4 + WGS84_F * (4 - 3 * ca2))
        next_lam = lon + (1 - c) * WGS84_F * sa * (
            sigma + c * ss * (c2sm + c * cs * (-1 + 2 * c2sm**2))
        )
        delta = np.max(np.abs(next_lam - lam), initial=0)
        lam = next_lam
        if delta < 1e-13:
            break
    else:
        raise ArithmeticError("WGS84 inverse failed to converge; no spherical fallback")
    # Evaluate at the converged longitude rather than the preceding iterate.
    sl, cl = np.sin(lam), np.cos(lam)
    ss = np.sqrt((cu2 * sl) ** 2 + (cu1 * su2 - su1 * cu2 * cl) ** 2)
    cs = su1 * su2 + cu1 * cu2 * cl
    sigma = np.arctan2(ss, cs)
    sa = np.divide(cu1 * cu2 * sl, ss, out=np.zeros_like(ss), where=ss != 0)
    ca2 = 1 - sa**2
    c2sm = cs - np.divide(2 * su1 * su2, ca2, out=np.zeros_like(cs), where=ca2 > 1e-24)
    usq = ca2 * (WGS84_A**2 - WGS84_B**2) / WGS84_B**2
    aa = 1 + usq / 16384 * (4096 + usq * (-768 + usq * (320 - 175 * usq)))
    bb = usq / 1024 * (256 + usq * (-128 + usq * (74 - 47 * usq)))
    ds = (
        bb
        * ss
        * (
            c2sm
            + bb
            / 4
            * (
                cs * (-1 + 2 * c2sm**2)
                - bb / 6 * c2sm * (-3 + 4 * ss**2) * (-3 + 4 * c2sm**2)
            )
        )
    )
    return np.where(same, 0.0, WGS84_B * aa * (sigma - ds))
