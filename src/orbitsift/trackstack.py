"""Joint track-stack in orbit space, for precovery of a one-opposition object on archival CCDs.

Input: per-CCD maps already made (``Z`` = matched-filter S/N map, ``s`` = expected S/N of the object per
pixel, 0 where masked; same shape, float32) with their WCS, the exposure and season of each CCD, and the
sky position of every orbit of the cloud at every exposure (``ra``, ``de``: (n_exp, n_orbits) deg).

For an orbit, T = sum(s_i Z_i) / sqrt(sum s_i^2) over the exposures it falls on (first CCD of the exposure
with s > 0; Z bilinear, s nearest pixel), valid when >= ``min_seasons`` seasons are covered. Nulls: the
same search with every lookup moved by 30-180" (A: one random move per exposure, B: one per season).
Injections add the matched-filter response of a point source along one orbit; LOSO drops a season, finds
the best orbit on the others and reads the dropped season there, against 400 moved reads.

The sampling and the search over orbits and nulls run in the Rust extension (``orbitsift_native``,
``stack_sample`` / ``stack_scan``; threads: ``RAYON_NUM_THREADS``); everything else is numpy.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ._native import lib


def _need(name):
    """The Rust kernel ``name``, or ImportError: trackstack has no numpy fallback."""
    if lib is None or not hasattr(lib, name):
        raise ImportError(f"trackstack needs the orbitsift_native extension with {name} (orbitsift-native >= 0.1.1; it "
                          "is not on PyPI: from a clone of the repository or the orbitsift sdist, pip install ./native)")
    return getattr(lib, name)


def season_of(mjd):
    """Observing season (year, the season starting 60 days before 1 January) of each MJD."""
    return np.floor((np.asarray(mjd) - 51544.5 + 60) / 365.25).astype(int) + 2000


class Stack:
    """ccds: list of dict(Z, s, wcs, exp): maps (ny, nx) float32, an astropy WCS, the exposure index.
    ra, de: (n_exp, n_orbits) deg. season: per exposure (any integers). fam: per orbit, 0..nfam-1."""

    def __init__(self, ccds, ra, de, season, fam=None, nfam=1, threads=8):
        _need("stack_scan")
        self.nexp, self.n = np.shape(ra)
        self.Z = [np.ascontiguousarray(c["Z"], np.float32) for c in ccds]
        self.S = [np.ascontiguousarray(c["s"], np.float32) for c in ccds]
        bad = [k for k, (z, s) in enumerate(zip(self.Z, self.S)) if not (np.isfinite(z).all() and np.isfinite(s).all())]
        if bad:          # a NaN makes T NaN for every orbit crossing it, and the search then finds no valid orbit
            raise ValueError(f"trackstack: non-finite Z or s in CCD(s) {bad[:10]}: set masked pixels to Z = 0, s = 0")
        self.exp = [int(c["exp"]) for c in ccds]
        self.seasons = sorted(set(np.asarray(season).tolist()))
        self.season = np.asarray(season)
        self.sidx = [self.seasons.index(y) for y in self.season]
        self.fam = np.zeros(self.n, np.uint32) if fam is None else np.asarray(fam, np.uint32)
        self.nfam = nfam

        def proj(c):                                   # wcslib releases the GIL: CCDs in parallel
            x, y = c["wcs"].all_world2pix(ra[c["exp"]], de[c["exp"]], 0, quiet=True)
            return np.ascontiguousarray(x, float), np.ascontiguousarray(y, float)
        with ThreadPoolExecutor(threads) as ex:
            xy = list(ex.map(proj, ccds))
        self.x, self.y = [a for a, _ in xy], [b for _, b in xy]
        # (dRA cos Dec, dDec) arcsec -> pixels: inverse of the CD matrix in "/px
        self.jinv = np.array([np.linalg.inv(c["wcs"].pixel_scale_matrix * 3600) for c in ccds])

    def px(self, shifts):
        """(K, n_exp, 2) arcsec -> (K, n_ccd, 2) pixels."""
        sh = np.asarray(shifts, float)[:, self.exp]                       # (K, nccd, 2)
        return np.ascontiguousarray(np.einsum("cij,kcj->kci", self.jinv, sh))

    def sample(self, shifts=None, sel=None):
        """(Z, s), each (K, n_exp, n) float32; sel = orbit indices (default all)."""
        shifts = np.zeros((1, self.nexp, 2)) if shifts is None else shifts
        x, y = (self.x, self.y) if sel is None else ([np.ascontiguousarray(a[sel]) for a in self.x], [np.ascontiguousarray(a[sel]) for a in self.y])
        return lib.stack_sample(self.Z, self.S, x, y, self.exp, self.nexp, self.px(shifts))

    def scan(self, shifts, excl=(), min_seasons=2):
        """Best T per family for every shift: T, j, den, n_valid, each (K, nfam)."""
        use = [y not in excl for y in self.season]
        return lib.stack_scan(self.Z, self.S, self.x, self.y, self.exp, self.sidx, use, min_seasons, self.fam, self.nfam, self.px(shifts))


def T_of(Z, S, season, excl=(), min_seasons=2):
    """numpy T over (n_exp, n) arrays (the reference implementation): T (-inf where not valid), den."""
    use = np.array([y not in excl for y in season])
    Zu, Su = Z[use], S[use]
    num, den = (Su * Zu).sum(0), np.sqrt((Su ** 2).sum(0))
    ns = sum(((Su[season[use] == y] > 0).any(0)).astype(int) for y in sorted(set(season[use].tolist())))
    return np.where((ns >= min_seasons) & (den > 0), num / np.maximum(den, 1e-9), -np.inf), den


def null_shifts(rng, n, season, kind="A", rmin=30.0, rmax=180.0):
    """(n, n_exp, 2) arcsec: A = one random move per exposure, B = one per season (draw order of the reference numpy search: angle, then radius)."""
    seasons = sorted(set(np.asarray(season).tolist()))
    out = np.zeros((n, len(season), 2))
    for k in range(n):
        def sh():
            t = rng.uniform(0, 2 * np.pi); r = rng.uniform(rmin, rmax); return (r * np.cos(t), r * np.sin(t))
        if kind == "A":
            out[k] = [sh() for _ in season]
        else:
            ss = {y: sh() for y in seasons}; out[k] = [ss[y] for y in season]
    return out


def inject(rng, n, Z0, S0, T0, ra, de, season, fam, nfam, fwhm, group=None, window=10, radius=3.0, dmags=(0.0, 0.3, 0.6)):
    """Injections on the sampled real maps: a point source on a random valid orbit of
    family n % nfam, matched-filter response exp(-d^2 / 2 sigma^2), sigma = fwhm / 2.355 * sqrt(2), at
    S/N s * 10^(-0.4 dm); recovered T = max over the orbits within ``radius``" of it at every covered
    exposure (prefiltered to |group - group[jt]| <= window when ``group`` is given). fwhm: per exposure, "."""
    out = []
    sg = np.asarray(fwhm) / 2.355 * np.sqrt(2)
    for k in range(n):
        f = k % nfam
        cand = np.flatnonzero((fam == f) & np.isfinite(T0))
        if not len(cand):
            continue
        jt = int(rng.choice(cand))
        near = np.flatnonzero(np.abs(group - group[jt]) <= window) if group is not None else np.arange(len(T0))
        dd = [np.hypot(((ra[i, near] - ra[i, jt] + 180) % 360 - 180) * np.cos(np.radians(de[i, jt])), de[i, near] - de[i, jt]) * 3600 for i in range(len(ra))]
        dmax = np.zeros(len(near))
        for i in range(len(ra)):
            dmax = np.maximum(dmax, np.where(S0[i, jt] > 0, dd[i], 0))
        keep = dmax < radius
        near = near[keep]
        rec = {}
        for dm in dmags:
            Zi = Z0[:, near].copy()
            for i in range(len(ra)):
                if S0[i, jt] > 0:
                    Zi[i] += S0[i, jt] * 10 ** (-0.4 * dm) * np.exp(-dd[i][keep] ** 2 / (2 * sg[i] ** 2))
            rec[str(dm)] = float(np.max(T_of(Zi, S0[:, near], season)[0]))
        out.append(dict(j=jt, fam=f, Sexp=float(np.sqrt((S0[:, jt] ** 2).sum())), Tinj=rec))
    return out


def loso(st, Z0, S0, rng, n_null=400, rmin=30.0, rmax=180.0):
    """Leave one season out: best orbit without season y (among those covered in y), its Z in y
    (Z_forced) against ``n_null`` reads of the same orbit moved by one random 30-180" shift."""
    season = st.season
    out = {}
    for y in st.seasons:
        m = season == y
        T, _ = T_of(Z0, S0, season, excl=(y,))
        T = np.where((S0[m] > 0).any(0), T, -np.inf)
        if not np.isfinite(T).any():
            continue
        j = int(np.argmax(T))
        sy = S0[m, j]
        if np.sqrt((sy ** 2).sum()) < 1:
            out[int(y)] = dict(note="expected S/N in season < 1", Sexp=float(np.sqrt((sy ** 2).sum())))
            continue
        zf = float((sy * Z0[m, j]).sum() / np.sqrt((sy ** 2).sum()))
        sh = np.zeros((n_null, st.nexp, 2))
        for k in range(n_null):
            t = rng.uniform(0, 2 * np.pi); r = rng.uniform(rmin, rmax); sh[k, :] = (r * np.cos(t), r * np.sin(t))
        zz, ss = st.sample(sh, sel=np.array([j]))
        zv, sv = zz[:, m, 0], ss[:, m, 0]
        ok = (sv > 0).any(1)
        nl = (sv[ok] * zv[ok]).sum(1) / np.sqrt((sv[ok] ** 2).sum(1))
        out[int(y)] = dict(T_without=float(T[j]), j=j, Z_forced=zf, Sexp=float(np.sqrt((sy ** 2).sum())), null_sd=float(nl.std()),
                           null_max=float(nl.max()), p=float((1 + (nl >= zf).sum()) / (1 + len(nl))))
    return out


def radec_corrected(states, t0, mjd_utc, site, ref_states, ref_ra, ref_de, i0, i1, w):
    """Cloud positions (n, n_exp) deg: two-body (``orbit.predict``, Rust when installed) plus the
    N-body minus two-body difference measured on a few reference states (``ref_ra``, ``ref_de`` from any
    exact propagator), interpolated per state as (1 - w) * d[i0] + w * d[i1]. The difference varies
    slowly across a cloud, so a few hundred reference states stand in for a full N-body grid."""
    from .orbit import predict
    ra, de = predict(states, t0, mjd_utc, site)
    r2, d2 = predict(ref_states, t0, mjd_utc, site)
    dra, dde = (np.asarray(ref_ra) - r2 + 180) % 360 - 180, np.asarray(ref_de) - d2
    w = np.asarray(w)[:, None]
    return (ra + (1 - w) * dra[i0] + w * dra[i1]) % 360, de + (1 - w) * dde[i0] + w * dde[i1]


def night_lookup(x0, v0, t0, gm, nights, pooled=False, want_pos=False):
    """Night stacks on tangent-plane tiles (shift-and-stack per night and velocity class, maps at 0.60"/px):
    for every orbit (states x0, v0 at t0, two-body RK4 with 40-day steps) and night, the bilinear nu and
    beta of the tile and velocity class it falls on (or, with ``pooled``, the night's max-pooled Z map read
    at the pixel at the floor of the position). nights: list of dict(jd, obs, vobs, frame=(ra0, dec0, th, X0, Y0), offset,
    tiles=(k, 6) int64 rows (i, j, first class, x0, y0, n_classes), cls (n_cls, 2), nu, be[, pool]).
    Returns (nu or Z, beta), each (n_night, n) float32, and the positions (n_night, n, 4) if ``want_pos``."""
    rows = np.array([[n["jd"], *n["obs"], *n["vobs"], *n["frame"], *n["offset"]] for n in nights], float)
    return _need("night_lookup")(np.ascontiguousarray(x0, float), np.ascontiguousarray(v0, float), float(t0), float(gm), rows,
                            [np.ascontiguousarray(n["tiles"], np.int64) for n in nights], [np.ascontiguousarray(n["cls"], np.float32) for n in nights],
                            [n["nu"] for n in nights], [n["be"] for n in nights],
                            [n["pool"] for n in nights] if pooled else None, want_pos)


def nms(x, y, kp, rad):
    """Greedy distinct peaks among candidates sorted by score: a candidate is a duplicate of a kept one
    when it lies within ``rad`` of it at every night. x, y: (n_night, n). Returns the kept indices."""
    return np.array(_need("track_nms")(np.ascontiguousarray(x, float), np.ascontiguousarray(y, float), int(kp), float(rad)), int)
