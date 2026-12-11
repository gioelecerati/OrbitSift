"""Barycentric two-body orbits: observer positions, propagation, astrometry, least-squares fitting,
uncertainty sampling and osculating elements.

A distant object orbits the barycentre of the Sun and planets, so a two-body orbit about the barycentre
with GM = GM_sun x (1 + planet masses) is good to ~0.1" over a few years for a TNO (a heliocentric
two-body orbit is off by tens of arcsec because of the Sun's reflex motion). Frames: ICRS equatorial,
positions in AU, velocities in AU/day, times in JD (TDB) inside, MJD (UTC) at the interface.
"""
import inspect
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import least_squares

from . import _native

_WORKERS = "workers" in inspect.signature(least_squares).parameters          # scipy >= 1.16

GM_SUN = 2.9591220828559115e-4                      # AU^3 / day^2
GM_BARY = GM_SUN * (1 + 1 / 6023600 + 1 / 408523.71 + 1 / 328900.56 + 1 / 3098708 + 1 / 1047.3486
                    + 1 / 3497.898 + 1 / 22902.98 + 1 / 19412.24)
C_AU_D = 173.1446326742403                          # speed of light, AU/day
AU_KM = 149597870.7
R_EARTH_AU = 6378.137 / AU_KM
EPS = np.radians(23.4392911)                        # J2000 obliquity
ECL = np.array([[1, 0, 0], [0, np.cos(EPS), np.sin(EPS)], [0, -np.sin(EPS), np.cos(EPS)]])  # ICRS -> ecliptic
POLE = ECL[2]                                        # ecliptic pole in ICRS
# Frame labels. States here are barycentric equatorial (ICRS axes) unless stated; elements are always
# referred to the ecliptic J2000 (obliquity EPS). ``convert`` moves states between frames and centres.
EQUATORIAL, ECLIPTIC = "equatorial", "ecliptic"
BARYCENTRIC, HELIOCENTRIC = "barycentric", "heliocentric"
OBSCODES_URL = "https://minorplanetcenter.net/iau/lists/ObsCodes.html"

# MPC parallax constants: east longitude [deg], rho cos(phi'), rho sin(phi') [Earth radii]
SITES = {"W84": (289.19358, 0.865572, -0.499793),   # Cerro Tololo, DECam
         "807": (289.1941, 0.86560, -0.49980),      # Cerro Tololo
         "695": (248.40533, 0.849504, 0.526425),    # Kitt Peak (Mayall, Mosaic3)
         "V00": (248.39981, 0.849456, 0.526492),    # Kitt Peak-Bok (90Prime)
         "568": (204.5278, 0.94171, 0.33725),       # Maunakea (CFHT MegaCam before 2022-10-04)
         "T14": (204.53109, 0.941717, 0.337240),    # Canada-France-Hawaii Telescope, Maunakea (from 2022-10-04)
         "T09": (204.52396, 0.941711, 0.337239),    # Subaru Telescope, Maunakea (HSC)
         "309": (289.59569, 0.909943, -0.414336),   # Cerro Paranal (VST OmegaCAM)
         "F51": (203.74409, 0.936241, 0.351543),    # Pan-STARRS 1, Haleakala
         "I41": (243.14022, 0.836322, 0.546875),    # Palomar (ZTF)
         "X05": (289.25058, 0.864981, -0.500958),   # Cerro Pachon (Rubin Observatory, Simonyi Survey Telescope)
         "500": (0.0, 0.0, 0.0)}                    # geocentre
_obs_cache = {}
CFHT_T14_MJD = 59856.0                               # 2022-10-04 00:00 UTC: the MPC rejects 568 from then; CFHT is T14


def cfht_site(mjd_utc):
    """MPC station of a CFHT observation at a UTC MJD: 568 before 2022-10-04, T14 from then."""
    return "568" if mjd_utc < CFHT_T14_MJD else "T14"


def site_constants(code):
    """(longitude, rho cos phi', rho sin phi') of an MPC observatory code; the MPC list is downloaded
    once into the cache for codes not built in."""
    code = str(code).strip().upper()
    if code not in SITES:
        from . import config, net
        path = config.cache_dir() / "ObsCodes.html"
        if not path.exists():
            b = net.fetch(OBSCODES_URL)
            if b"Geocentric" not in b:                     # an error page, not the list: never cache it
                raise net.ServiceError("MPC ObsCodes: unexpected answer " + repr(b[:200]))
            net.save(path, b)
        for line in path.read_text(errors="replace").splitlines():
            if line[:4].rstrip() == code:
                try:
                    SITES[code] = (float(line[4:13]), float(line[13:21]), float(line[21:30]))
                except ValueError:
                    raise ValueError(f"MPC site {code} has no fixed ground position") from None
                break
        else:
            raise ValueError(f"unknown MPC site code {code}")
    return SITES[code]


def observer(mjd_utc, site="W84"):
    """Observer at UTC MJDs -> (JD TDB (n,), barycentric ICRS position (n, 3) [AU]).

    Geocentre from astropy's built-in ephemeris (~km); site offset from the MPC parallax constants rotated
    by GMST (precession, nutation, UT1-UTC and polar motion ignored: < 2 mas at 30 AU)."""
    mjd = np.atleast_1d(np.asarray(mjd_utc, float))
    key = np.round(mjd, 8)
    new = [k for k in np.unique(key).tolist() if (site, k) not in _obs_cache]
    if new:
        from astropy.coordinates import get_body_barycentric
        from astropy.time import Time
        t = Time(new, format="mjd", scale="utc")
        geo = get_body_barycentric("earth", t).xyz.to("au").value.T
        lon, rc, rs = site_constants(site)
        lst = np.radians(280.46061837 + 360.98564736629 * (np.array(new) - 51544.5) + lon)
        off = R_EARTH_AU * np.c_[rc * np.cos(lst), rc * np.sin(lst), np.full(len(new), rs)]
        for k, jd, x in zip(new, t.tdb.jd, geo + off):
            _obs_cache[(site, k)] = (jd, x)
    v = [_obs_cache[(site, k)] for k in key.tolist()]
    return np.array([a for a, _ in v]), np.array([b for _, b in v]).reshape(-1, 3)


def unit(ra, dec):
    """Unit vectors (..., 3) for RA/Dec in degrees."""
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def centre_ra(ra, f=np.mean):
    """f (np.mean or np.median) of RA values [deg] spanning less than 180 deg, across RA 0/360 too."""
    ra = np.asarray(ra) % 360
    if np.ptp(ra) > 180:
        ra = np.where(ra >= 180, ra - 360, ra)
    return float(f(ra)) % 360


def _stumpff(z, zs):
    """Stumpff C(z), S(z); all-elliptic arrays (the usual case) skip the other branches (same values)."""
    if (z > 1e-8).all():
        return (1 - np.cos(zs)) / zs ** 2, (zs - np.sin(zs)) / zs ** 3
    return (np.where(z > 1e-8, (1 - np.cos(zs)) / zs ** 2, np.where(z < -1e-8, (np.cosh(zs) - 1) / zs ** 2, 0.5)),
            np.where(z > 1e-8, (zs - np.sin(zs)) / zs ** 3, np.where(z < -1e-8, (np.sinh(zs) - zs) / zs ** 3, 1 / 6)))


def _hyp_chi(a1, a2, al, dt, sq):
    """First guess of the universal anomaly for hyperbolic states (al < 0), element by element: the hyperbolic Kepler
    equation e sinh H - H = M solved by Newton from asinh(M / e) (one overshoot, then monotonic), chi = (H - H0) /
    sqrt(-al). sqrt(GM) dt / r0 overshoots by orders of magnitude from small r0 at long dt, and Newton then needs
    hundreds of steps down cosh (or overflows). nan where it fails."""
    with np.errstate(all="ignore"):
        nal = -al
        w = np.sqrt(nal)
        a, b = a2, a1 * w                                   # e cosh H0, e sinh H0
        e = np.sqrt((a - b) * (a + b))
        h0 = np.arcsinh(b / e)
        m = b - h0 + sq * (nal * w) * dt
        h = np.arcsinh(m / e)
        act = np.flatnonzero(np.isfinite(h))
        for _ in range(100):
            x, ea, ma = h[act], e[act], m[act]
            d = (ea * np.sinh(x) - x - ma) / (ea * np.cosh(x) - 1)
            h[act] = x - d
            act = act[~(np.abs(d) < 1e-12)]
            if not len(act):
                break
        return (h - h0) / w


def kepler(x0, v0, dt, gm=GM_BARY, rows=False):
    """Two-body propagation (universal variables, any eccentricity). x0, v0: (k, 3) states; dt: (m,) or
    (k, m) days -> positions (k, m, 3). Newton stops when every step is < 1e-11; rows=True: each state
    stops on its own, exactly as if propagated in a call of its own."""
    x0, v0 = np.atleast_2d(x0), np.atleast_2d(v0)
    dt = np.asarray(dt, float)
    if _native.lib is not None:
        d = np.atleast_1d(dt)
        d = np.ascontiguousarray(np.broadcast_to(d, (len(x0), d.shape[-1])))
        return _native.lib.kepler(np.ascontiguousarray(x0, float), np.ascontiguousarray(v0, float), d, float(gm), rows)
    r0 = np.linalg.norm(x0, axis=1)[:, None]
    vr0 = (x0 * v0).sum(1)[:, None] / r0
    al = 2 / r0 - (v0 * v0).sum(1)[:, None] / gm
    sq = np.sqrt(gm)
    chi = np.where(al > 0, sq * np.abs(al) * dt, sq * dt / r0) * np.ones_like(r0)
    a1, a2, a3 = r0 * vr0 / sq, 1 - al * r0, sq * dt * np.ones_like(r0)       # loop invariants
    hyp = np.broadcast_to(al < 0, chi.shape)
    if hyp.any():                                                             # elliptic states: unchanged
        h = _hyp_chi(*(np.broadcast_to(v, chi.shape)[hyp] for v in (a1, a2, al, dt * np.ones_like(r0))), sq)
        chi[hyp] = np.where(np.isfinite(h), h, chi[hyp])
    C, S = np.empty_like(chi), np.empty_like(chi)
    act = slice(None)                                                         # rows still iterating
    with np.errstate(over="ignore", invalid="ignore"):
        for _ in range(50):
            c, al_, b1, b2, b3, r = chi[act], al[act], a1[act], a2[act], a3[act], r0[act]
            z = al_ * c ** 2
            zs = np.sqrt(np.abs(z)) + 1e-30
            Cz, Sz = _stumpff(z, zs)
            F = b1 * c ** 2 * Cz + b2 * c ** 3 * Sz + r * c - b3
            dF = b1 * c * (1 - z * Sz) + b2 * c ** 2 * Cz + r
            step = F / dF
            chi[act], C[act], S[act] = c - step, Cz, Sz
            if not rows:
                if np.nanmax(np.abs(step)) < 1e-11:
                    break
                continue
            ix = np.arange(len(chi))[act]
            act = ix[~(np.fmax.reduce(np.abs(step), axis=1) < 1e-11)]
            if not len(act):
                break
    f = 1 - chi ** 2 / r0 * C
    g = dt - chi ** 3 / sq * S
    return f[..., None] * x0[:, None, :] + g[..., None] * v0[:, None, :]


def radec(x0, v0, t0, jd, obs, gm=GM_BARY, rows=False):
    """Astrometric RA/Dec [deg], arrays (k, m), of k states at epoch t0 (JD TDB) seen at m times jd
    (JD TDB) from observer positions obs (m, 3); light time included. rows=True: every state exactly as
    in a call of its own."""
    if _native.lib is not None:
        return _native.lib.radec(np.ascontiguousarray(np.atleast_2d(x0), float), np.ascontiguousarray(np.atleast_2d(v0), float),
                                 float(t0), np.ascontiguousarray(jd, float).ravel(), np.ascontiguousarray(obs, float).reshape(-1, 3),
                                 float(gm), rows)
    lt = 0.0
    for _ in range(3):
        p = kepler(x0, v0, jd - t0 - lt, gm, rows) - obs
        d = np.linalg.norm(p, axis=-1)
        lt = d / C_AU_D
    return np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360, np.degrees(np.arcsin(p[..., 2] / d))


def predict(states, t0, mjd_utc, site="W84"):
    """RA, Dec [deg] arrays (k, m) of k states (k, 6) at epoch t0 (JD TDB) at UTC MJDs from ``site``."""
    states = np.atleast_2d(states)
    jd, obs = observer(mjd_utc, site)
    return radec(states[:, :3], states[:, 3:], t0, jd, obs)


def extent(ra, dec):
    """Central 95% extent (major, minor) [arcsec] of a cloud of predicted positions."""
    a0, d0 = centre_ra(ra, np.median), np.median(dec)
    x = ((ra - a0 + 180) % 360 - 180) * np.cos(np.radians(d0)) * 3600
    y = (dec - d0) * 3600
    _, vec = np.linalg.eigh(np.cov(x, y))
    p = np.c_[x, y] @ vec
    return [float(np.ptp(np.percentile(p[:, k], [2.5, 97.5]))) for k in (1, 0)]


def is_bound(x, v):
    return float(v @ v) < 2 * GM_BARY / float(np.linalg.norm(x))


@dataclass
class Node:
    chi2: float
    r: float
    vr: float
    q: np.ndarray
    jac: np.ndarray
    bound: bool


class Arc:
    """Astrometric observations to fit: UTC MJDs, RA/Dec [deg], per-point sigma [arcsec] and MPC site(s).

    States are parameterised relative to a reference observation (``ref``): offsets on the sky [arcsec]
    from its position, barycentric distance r [AU] and velocity [1e-3 AU/day], at its time t0 (JD TDB).
    ``extend`` keeps the reference, so states and samples of the shorter arc stay valid."""

    def __init__(self, mjd, ra, dec, sigma=0.15, site="W84", ref=None):
        self.mjd, self.ra, self.dec = (np.atleast_1d(np.asarray(x, float)) for x in (mjd, ra, dec))
        self.sigma = np.broadcast_to(np.asarray(sigma, float), self.mjd.shape).copy()
        self.site = np.broadcast_to(np.asarray(site, dtype=object), self.mjd.shape).copy()
        self.jd, self.obs = np.empty(len(self.mjd)), np.empty((len(self.mjd), 3))
        for s in set(self.site.tolist()):
            m = self.site == s
            self.jd[m], self.obs[m] = observer(self.mjd[m], s)
        if ref is None:
            k = int(np.argmin(np.abs(self.jd - self.jd.mean())))
            ref = (self.jd[k], self.obs[k], self.ra[k], self.dec[k])
        self.ref = ref
        self.t0, self.o0, self.ra0, self.dec0 = ref

    def __len__(self):
        return len(self.mjd)

    @property
    def days(self):
        return float(np.ptp(self.mjd))

    def extend(self, mjd, ra, dec, sigma=None, site="W84"):
        """This arc plus extra points (same reference)."""
        mjd = np.atleast_1d(mjd)
        s = np.broadcast_to(np.median(self.sigma) if sigma is None else sigma, mjd.shape)
        return Arc(np.r_[self.mjd, mjd], np.r_[self.ra, ra], np.r_[self.dec, dec], np.r_[self.sigma, s],
                   np.r_[self.site, np.broadcast_to(np.asarray(site, dtype=object), mjd.shape)], ref=self.ref)

    def residuals(self, x0, v0):
        """(2n,) residuals (dRA cos Dec, then dDec) in units of sigma."""
        ra, dec = radec(x0, v0, self.t0, self.jd, self.obs)
        dra = ((ra[0] - self.ra + 180) % 360 - 180) * np.cos(np.radians(self.dec)) * 3600
        return np.r_[dra, (dec[0] - self.dec) * 3600] / np.r_[self.sigma, self.sigma]

    def residuals_many(self, states):
        """``residuals`` of many (x0, v0) at once -> (k, 2n), each row as computed alone."""
        ra, dec = radec(np.array([x for x, _ in states]), np.array([v for _, v in states]), self.t0, self.jd, self.obs,
                        rows=True)
        dra = ((ra - self.ra + 180) % 360 - 180) * np.cos(np.radians(self.dec)) * 3600
        return np.concatenate([dra, (dec - self.dec) * 3600], 1) / np.r_[self.sigma, self.sigma]

    def _lsq(self, to_state, x0, max_nfev):
        """Levenberg-Marquardt (MINPACK) on residuals(*to_state(q)); with scipy >= 1.16 the finite-difference
        columns of each Jacobian are evaluated together (same values, fewer calls)."""
        kw = {}
        if _WORKERS:
            kw["workers"] = lambda _, qs: list(self.residuals_many([to_state(q) for q in qs]))
        return least_squares(lambda q: self.residuals(*to_state(q)), x0, method="lm", max_nfev=max_nfev, **kw)

    def state(self, q, r, vr):
        """q = (dRA cos Dec ", dDec ", two tangential velocity components) at distance r [AU] and radial
        velocity vr [1e-3 AU/d] -> (x0, v0) at t0."""
        if _native.lib is not None:
            return _native.lib.arc_state(float(self.ra0), float(self.dec0), self.o0, POLE, q, float(r), float(vr))
        l = unit(self.ra0 + q[0] / 3600 / np.cos(np.radians(self.dec0)), self.dec0 + q[1] / 3600)
        b = self.o0 @ l
        x0 = self.o0 + (-b + np.sqrt(b * b - self.o0 @ self.o0 + r * r)) * l
        xh = x0 / r
        e1 = np.cross(POLE, xh)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(xh, e1)
        return x0, (vr * xh + q[2] * e1 + q[3] * e2) / 1e3

    def from_p6(self, p):
        """p6 = (dRA cos Dec ", dDec ", r, vx, vy, vz [1e-3 AU/d]) -> (x0, v0)."""
        x0, _ = self.state([p[0], p[1], 0, 0], p[2], 0)
        return x0, np.asarray(p[3:], float) / 1e3

    def to_p6(self, x0, v0):
        l = (x0 - self.o0) / np.linalg.norm(x0 - self.o0)
        ra, dec = np.degrees(np.arctan2(l[1], l[0])) % 360, np.degrees(np.arcsin(l[2]))
        return np.r_[((ra - self.ra0 + 180) % 360 - 180) * np.cos(np.radians(self.dec0)) * 3600,
                     (dec - self.dec0) * 3600, np.linalg.norm(x0), np.asarray(v0) * 1e3]

    def fit_node(self, r, vr, q0=None):
        """Best q at fixed (r, vr)."""
        if q0 is None:
            q0 = self._guess(r)
        k = self._lsq(lambda q: self.state(q, r, vr), q0, 200)
        x0, v0 = self.state(k.x, r, vr)
        return Node(2 * k.cost, r, vr, k.x, k.jac, is_bound(x0, v0))

    def _guess(self, r):
        """Tangential velocity from the earliest and latest positions put at distance r (any point order)."""
        first, last = int(np.argmin(self.jd)), len(self.jd) - 1 - int(np.argmax(self.jd[::-1]))
        P = []
        for k in (first, last):
            l = unit(self.ra[k], self.dec[k])
            o = self.obs[k]
            b = o @ l
            P.append(o + (-b + np.sqrt(b * b - o @ o + r * r)) * l)
        v = (P[1] - P[0]) / max(self.jd[last] - self.jd[first], 1e-3)
        x0, _ = self.state([0, 0, 0, 0], r, 0)
        xh = x0 / r
        e1 = np.cross(POLE, xh)
        e1 /= np.linalg.norm(e1)
        return np.array([0, 0, v @ e1 * 1e3, v @ np.cross(xh, e1) * 1e3])

    def scan(self, rs, nv=7, vrs=None, bound=True):
        """Nodes on a grid of distance x radial velocity (by default nv - 2 values inside the bound range; bound=False:
        nv values in |vr| <= 2 sqrt(GM / r), the speed of a hyperbolic orbit with v_inf = escape speed at r)."""
        out = []
        for r in rs:
            try:
                n0 = self.fit_node(r, 0.0 if vrs is None else vrs[0])
            except ValueError:                              # propagation overflow (unbound grids at small r): no node
                continue
            q = n0.q
            if vrs is not None:
                grid = vrs
            elif bound:
                vmax = np.sqrt(max(0.0, 2 * GM_BARY / r - (n0.q[2] ** 2 + n0.q[3] ** 2) / 1e6)) * 1e3
                grid = np.linspace(-vmax, vmax, nv)[1:-1] if vmax > 0 else []
            else:
                grid = np.linspace(-1, 1, nv) * 2 * np.sqrt(GM_BARY / r) * 1e3
            for vr in grid:
                try:
                    n = self.fit_node(r, vr, q)
                except ValueError:
                    continue
                q = n.q
                out.append(n)
        return out

    def fit6(self, p0):
        """Free 6-parameter least squares from p0 -> (p, chi2)."""
        k = self._lsq(self.from_p6, p0, 400)
        return k.x, 2 * k.cost

    def jac6(self, p):
        """Numerical Jacobian of the residuals with respect to p6."""
        H = np.array([1e-3, 1e-3, 1e-5, 1e-5, 1e-5, 1e-5])
        R = self.residuals_many([self.from_p6(p + dp) for dp in np.diag(H)] + [self.from_p6(p - dp) for dp in np.diag(H)])
        return np.array([(R[k] - R[6 + k]) / (2 * H[k]) for k in range(6)]).T


@dataclass
class Orbit:
    """Best-fit state at epoch t0 (JD TDB), Cartesian covariance (6, 6) and fit statistics. The state and
    covariance are barycentric equatorial (ICRS axes): see ``frame``, ``center`` and ``convert``."""
    frame: ClassVar[str] = EQUATORIAL
    center: ClassVar[str] = BARYCENTRIC
    x0: np.ndarray
    v0: np.ndarray
    t0: float
    cov: np.ndarray
    chi2: float
    n: int
    rms: float                 # arcsec, per coordinate
    days: float
    residuals: np.ndarray      # (n, 2) arcsec

    @property
    def state(self):
        return np.r_[self.x0, self.v0]

    @property
    def bound(self):
        return is_bound(self.x0, self.v0)

    @property
    def r(self):
        return float(np.linalg.norm(self.x0))

    def elements(self):
        return elements(self.x0, self.v0)

    def state_in(self, frame=ECLIPTIC, center=BARYCENTRIC):
        """The state (6,) in another frame / centre."""
        return convert(self.state, self.t0, frame, center)

    def to_dict(self):
        return dict(frame=self.frame, center=self.center, t0_jd_tdb=self.t0, x0=self.x0.tolist(), v0=self.v0.tolist(), cov=self.cov.tolist(),
                    chi2=self.chi2, n=self.n, rms_arcsec=self.rms, arc_days=self.days, r_au=self.r,
                    bound=self.bound, elements_bary=self.elements(), elements_helio=helio_elements(self.x0, self.v0, self.t0),
                    residuals_arcsec=np.round(self.residuals, 3).tolist())


def _orbit(arc, p):
    x0, v0 = arc.from_p6(p)
    res = arc.residuals(x0, v0)
    J = arc.jac6(p)
    n = len(arc)
    chi2 = float(res @ res)
    cov_p = np.linalg.pinv(J.T @ J) * max(1.0, chi2 / max(1, 2 * n - 6))
    Js = np.empty((6, 6))                            # d(state)/d(p6)
    H = np.array([1e-3, 1e-3, 1e-5, 1e-5, 1e-5, 1e-5])
    for k in range(6):
        dp = np.zeros(6)
        dp[k] = H[k]
        Js[:, k] = (np.r_[arc.from_p6(p + dp)] - np.r_[arc.from_p6(p - dp)]).ravel() / (2 * H[k])
    rr = res * np.r_[arc.sigma, arc.sigma]
    return Orbit(x0, v0, float(arc.t0), Js @ cov_p @ Js.T, chi2, n, float(np.sqrt(np.mean(rr ** 2))), arc.days,
                 np.c_[rr[:n], rr[n:]])


def fit(arc, r_min=15.0, r_max=200.0, nv=7, r_guess=None, bound=True):
    """Best bound barycentric orbit, or None if no bound orbit exists.

    A grid of distances (2% steps from r_min to r_max, or +-30% around r_guess) x radial velocities
    gives the best bound starting point; a free 6-parameter least-squares fit then polishes it (kept
    only if it stays bound and improves chi2). Fewer than 3 rows: None (fewer residuals than unknowns).
    bound=False: parabolic and hyperbolic orbits too (wider radial-velocity grid, no bound filter); r_min can go down
    to ~1 AU (distances the reference line of sight cannot reach from the observer are skipped). Inside ~10 AU the
    barycentric two-body model ignores the planets and the Sun's reflex: fine for arcs of weeks, use Find_Orb beyond."""
    if len(arc) < 3:
        return None
    if r_guess:
        r_min, r_max = max(r_min, 0.7 * r_guess), 1.3 * r_guess
    rs = r_min * 1.02 ** np.arange(int(np.log(r_max / r_min) / np.log(1.02)) + 1)
    b = arc.o0 @ unit(arc.ra0, arc.dec0)
    rs = rs[rs * rs > arc.o0 @ arc.o0 - b * b]       # the line of sight reaches distance r (always true beyond ~1.02 AU)
    nodes = [n for n in arc.scan(rs, nv, bound=bound) if n.bound or not bound]
    if not nodes:
        return None
    best = min(nodes, key=lambda n: n.chi2)
    p0 = arc.to_p6(*arc.state(best.q, best.r, best.vr))
    p, chi2 = arc.fit6(p0)
    if (bound and not is_bound(*arc.from_p6(p))) or chi2 > best.chi2:
        p = p0
    return _orbit(arc, p)


def sample(arc, orb, n=1000, method="auto", seed=1, grid=21, bound=True):
    """Orbit uncertainty samples (m, 6) at orb.t0 (barycentric equatorial, like orb), bound orbits only
    (bound=False: unbound ones too, as from ``fit(..., bound=False)``); row 0 = best fit.

    'linear': Gaussian draws from the fit covariance (good for arcs over about a year).
    'ranging': nodes on a distance x radial-velocity grid around the best fit, weighted by
    exp(-dchi2 / 2 / s) (s = max(1, chi2_min/dof)), each with a Gaussian draw of the other 4
    parameters. The grid follows the axes of the linear (r, vr) error ellipse (+-8 sigma, the long axis
    kept within 20% in r and the bound vr range), so it resolves the narrow diagonal valley of
    arcs of weeks; its box shrinks to the best fit and the dchi2 < 16 s nodes 3 times. Needed for
    short arcs, where distance and radial velocity are poorly constrained and the linear covariance is wrong.
    'auto': ranging if the arc is shorter than 300 days.
    'both': the union of n - n//2 ranging and n//2 linear samples (row 0 = best fit): either cloud alone can
    miss the object when an arc of a few nights is extrapolated by years."""
    if method == "both":
        return np.r_[sample(arc, orb, n - n // 2, "ranging", seed, grid, bound), sample(arc, orb, n // 2 + 1, "linear", seed, bound=bound)[1:]]
    rng = np.random.default_rng(seed)
    if method == "auto":
        method = "ranging" if arc.days < 300 else "linear"
    if method == "linear":
        S = rng.multivariate_normal(orb.state, orb.cov, n)
        S = S[[is_bound(s[:3], s[3:]) or not bound for s in S]]
        return np.r_[[orb.state], S[1:]]
    dof = max(1, 2 * len(arc) - 6)
    x, v, r0 = orb.x0, orb.v0, orb.r
    vr0 = x @ v / r0
    vmax = np.sqrt(max(2 * GM_BARY / r0 - (v @ v - vr0 ** 2), 1e-12) if bound else 4 * GM_BARY / r0) * 1e3
    J = np.zeros((2, 6))                                 # d(r, vr [1e-3 AU/d]) / d(state)
    J[0, :3], J[1, :3], J[1, 3:] = x / r0, (v - vr0 * x / r0) / r0 * 1e3, x / r0 * 1e3
    lam, E = np.linalg.eigh(J @ orb.cov @ J.T)
    E = E * np.sqrt(np.maximum(lam, 1e-12))              # columns: 1-sigma axes of the linear (r, vr) ellipse
    h = np.minimum(8.0, np.min(np.array([[0.2 * r0], [vmax]]) / (np.abs(E) + 1e-300), 0))   # long axis kept in the box
    lo, hi = -h, h
    cmin = orb.chi2
    for _ in range(3):
        B, P = [], []
        for a in np.linspace(lo[0], hi[0], grid):
            q = None
            for b in np.linspace(lo[1], hi[1], grid):
                r, vr = np.array([r0, vr0 * 1e3]) + E @ [a, b]
                if r > 1.5:
                    nd = arc.fit_node(r, vr, q)
                    q = nd.q
                    if nd.bound or not bound:
                        B.append(nd)
                        P.append((a, b))
        c, P = np.array([b.chi2 for b in B]), np.array(P)
        cmin = min(cmin, c.min())
        scale = max(1.0, cmin / dof)
        W = np.r_[P[c - cmin < 16 * scale], [[0, 0]]]   # box of the dchi2 < 16 s nodes and the best fit
        d = np.ptp(W, 0) / 10 + 0.1
        lo, hi = W.min(0) - d, W.max(0) + d
    w = np.exp(-(c - c.min()) / 2 / scale)
    out = [orb.state]
    for k in rng.choice(len(B), n - 1, p=w / w.sum()):
        b = B[k]
        q = rng.multivariate_normal(b.q, np.linalg.pinv(b.jac.T @ b.jac) * scale)
        x0, v0 = arc.state(q, b.r, b.vr)
        if is_bound(x0, v0) or not bound:
            out.append(np.r_[x0, v0])
    return np.array(out)


def elements(x, v, gm=GM_BARY, frame=EQUATORIAL, center=BARYCENTRIC):
    """Osculating ecliptic J2000 elements of a state (AU, AU/d) given in ``frame`` (equatorial = ICRS axes,
    or ecliptic): dict a [AU], e, i, node, peri, M [deg], frame='ecliptic' and ``center`` (a label: pass
    the GM that goes with it, GM_SUN for heliocentric)."""
    _check(frame, center)
    if frame == EQUATORIAL:
        x, v = ECL @ np.asarray(x, float), ECL @ np.asarray(v, float)
    else:
        x, v = np.asarray(x, float), np.asarray(v, float)
    r = np.linalg.norm(x)
    h = np.cross(x, v)
    hn = h / np.linalg.norm(h)
    ev = np.cross(v, h) / gm - x / r
    e = float(np.linalg.norm(ev))
    a = float(1 / (2 / r - v @ v / gm))
    n = np.cross([0, 0, 1.0], hn)
    nu = np.arctan2(np.cross(ev, x) @ hn, ev @ x)
    if e < 1:
        E = 2 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
        M = float(np.degrees(E - e * np.sin(E)) % 360)
    else:
        M = float("nan")
    return dict(a=a, e=e, i=float(np.degrees(np.arccos(hn[2]))), node=float(np.degrees(np.arctan2(n[1], n[0])) % 360),
                peri=float(np.degrees(np.arctan2(np.cross(n, ev) @ hn, n @ ev)) % 360), M=M, frame=ECLIPTIC, center=center)


def helio_elements(x, v, t0):
    """Heliocentric osculating ecliptic elements (comparable with JPL/MPC) of a barycentric state at t0 (JD TDB)."""
    from astropy.coordinates import get_body_barycentric_posvel
    from astropy.time import Time
    p, w = get_body_barycentric_posvel("sun", Time(t0, format="jd", scale="tdb"))
    return elements(np.asarray(x) - p.xyz.to("au").value, np.asarray(v) - w.xyz.to("au/d").value, GM_SUN,
                    center=HELIOCENTRIC)


def _check(frame, center):
    if frame not in (EQUATORIAL, ECLIPTIC) or center not in (BARYCENTRIC, HELIOCENTRIC):
        raise ValueError(f"frame must be '{EQUATORIAL}' or '{ECLIPTIC}', center '{BARYCENTRIC}' or '{HELIOCENTRIC}'")


def _sun(t0):
    """Barycentric ICRS state (6,) of the Sun at t0 (JD TDB)."""
    from astropy.coordinates import get_body_barycentric_posvel
    from astropy.time import Time
    p, w = get_body_barycentric_posvel("sun", Time(t0, format="jd", scale="tdb"))
    return np.r_[p.xyz.to("au").value, w.xyz.to("au/d").value]


def convert(states, t0, frame=ECLIPTIC, center=BARYCENTRIC, from_frame=EQUATORIAL, from_center=BARYCENTRIC):
    """Cartesian states (6,) or (n, 6) [AU, AU/d] at t0 (JD TDB) from (from_frame, from_center) to (frame,
    center). Frames: 'equatorial' (ICRS axes) or 'ecliptic' (J2000, obliquity EPS); centres: 'barycentric'
    or 'heliocentric'. OrbitSift's own states are equatorial barycentric (the defaults of from_*)."""
    _check(frame, center)
    _check(from_frame, from_center)
    s = np.array(states, float)
    if from_frame == ECLIPTIC:
        s[..., :3], s[..., 3:] = s[..., :3] @ ECL, s[..., 3:] @ ECL
    if from_center != center:
        s += _sun(t0) if from_center == HELIOCENTRIC else -_sun(t0)
    if frame == ECLIPTIC:
        s[..., :3], s[..., 3:] = s[..., :3] @ ECL.T, s[..., 3:] @ ECL.T
    return s


def state_from_elements(a, e, i, node, peri, M, t0, helio=True, frame=EQUATORIAL, center=BARYCENTRIC):
    """State (6,) from ecliptic J2000 elements [AU, deg] at t0 (JD TDB); heliocentric elements (JPL/MPC
    style) by default. The state is barycentric equatorial (ICRS axes) unless frame / center say otherwise."""
    i, node, peri, M = np.radians([i, node, peri, M])
    gm = GM_SUN if helio else GM_BARY
    E = M
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    P = np.array([np.cos(node) * np.cos(peri) - np.sin(node) * np.sin(peri) * np.cos(i),
                  np.sin(node) * np.cos(peri) + np.cos(node) * np.sin(peri) * np.cos(i), np.sin(peri) * np.sin(i)])
    Q = np.array([-np.cos(node) * np.sin(peri) - np.sin(node) * np.cos(peri) * np.cos(i),
                  -np.sin(node) * np.sin(peri) + np.cos(node) * np.cos(peri) * np.cos(i), np.cos(peri) * np.sin(i)])
    nmo = np.sqrt(gm / a ** 3)
    den = 1 - e * np.cos(E)
    x = a * (np.cos(E) - e) * P + a * np.sqrt(1 - e * e) * np.sin(E) * Q
    v = -a * nmo * np.sin(E) / den * P + a * nmo * np.sqrt(1 - e * e) * np.cos(E) / den * Q
    x, v = ECL.T @ x, ECL.T @ v
    if helio:
        from astropy.coordinates import get_body_barycentric_posvel
        from astropy.time import Time
        p, w = get_body_barycentric_posvel("sun", Time(t0, format="jd", scale="tdb"))
        x, v = x + p.xyz.to("au").value, v + w.xyz.to("au/d").value
    s = np.r_[x, v]
    return s if (frame, center) == (EQUATORIAL, BARYCENTRIC) else convert(s, t0, frame, center)


def free_fit(arc, r_guess, vr_guess=0.0):
    """Exact barycentric two-body fit, bound or not, started near a known distance: the best of the (r, vr) nodes at
    r_guess x (0.94 ... 1.06) and vr in {0, vr_guess}, then a free 6-parameter fit. Two least-squares problems instead of
    ``fit``'s grid: for links whose distance the linker already knows (near mode). -> Orbit or None."""
    nodes, q = [], None
    for r in r_guess * np.array([0.94, 0.97, 1.0, 1.03, 1.06]):
        for vr in sorted({0.0, float(vr_guess)}):
            n = arc.fit_node(r, vr, q)
            q = n.q
            nodes.append(n)
    best = min(nodes, key=lambda n: n.chi2)
    p0 = arc.to_p6(*arc.state(best.q, best.r, best.vr))
    p, chi2 = arc.fit6(p0)
    return _orbit(arc, p if chi2 <= best.chi2 else p0)


def kepler_test(arc, kepler_rms_max=0.2, r_guess=None, **fit_kw):
    """Does a bound barycentric orbit (``bound=False`` in fit_kw: any orbit) fit these detections to within
    ``kepler_rms_max`` arcsec rms?
    Linking assumes a simplified motion model; this rejects chance alignments that it lets through.
    -> dict(passed, rms, r, a, e, i) (rms = inf when no bound orbit exists)."""
    orb = fit(arc, r_guess=r_guess, **fit_kw)
    if orb is None:
        return dict(passed=False, rms=float("inf"), r=None, a=None, e=None, i=None)
    el = orb.elements()
    return dict(passed=bool(orb.rms <= kepler_rms_max), rms=orb.rms, r=orb.r, a=el["a"], e=el["e"], i=el["i"])
