"""Anchor linker for dense tiles (``link --mode dense``): the core of the survey's 2026 NSC DR2 production run.

``link.link`` seeds a link from every pair of nights and every distance slice. On tiles with many exposures per night
and many artefacts that is where the time goes, and most of what it links there is chance. This linker starts from
anchors instead and uses what the catalogue knows about each exposure (pointing, depth):

0. Row reductions before any pairing (``expcap``, ``clump``). An exposure with more than ``EXPMAX`` rows in the tile is
   dropped whole (the static-source veto failed there) and covers nothing. The clump mask drops the rows of a sky cell
   that holds more rows of its own exposure than max(``CMIN``, ``CLUMP`` x the exposure's mean), in 30" cells and then
   in 120" cells on the survivors: ghosts, halos, stray light and trails, which move coherently from night to night
   where no control reproduces them. A real object gives one row per exposure and only loses the rows that fall in a
   masked cell.
1. Flags per row (``prep``): ``SEED`` (no row of another night within 0.5": not stationary), ``MERGED`` (a catalogue
   row of >= 2 same-night detections), ``U`` (uncovered: no other deep enough exposure of the night covers the row, so a
   same-night partner was impossible).
2. Same-night partners: rows of other exposures of the night whose offset fits a bound orbit at some distance.
3. Anchors: ``SEED`` rows with a partner or ``MERGED`` (confirmed on their night) or ``U``. A row that could have had a
   partner and has none is never an anchor: that removes the single junk detections of nights with several exposures.
4. Seeds: the k nearest nights (within ``dtmax``) with an exposure covering the anchor deeply enough; a second row in
   the bound-orbit capsule, a third on a later night of the list from a closed-form (gamma, gamma-dot).
5. Growth: a 6-parameter Gauss-Newton fit (per-row sigma from FWHM and S/N, one fixed distance prior: a link depends
   only on its members), then night by night inside the fit's prediction ellipse; single detections join here. A link
   stays in one season (the extension reaches ``dtext`` beyond its arc); multi-season objects need ``link.link``.
6. Kept: >= ``nmin`` nights; a link without any night of >= 2 detections needs ``nminu`` nights. Each link carries its
   evidence counters (``tn``: nights with >= 2 detections, ``found`` / ``expn``: nights where the fit predicts a deep
   exposure and the object is / should be there, ``intra_n`` / ``intra_c``: rows where another exposure of the night
   could / did confirm it).

The compiled core (``orbitsift-native``, ``dense_link``) and ``_link_py`` here are the same algorithm; the core is the
survey's own (``dlcore``) with its input and output changed and six exact speed-ups (native/src/dense.rs, S1-S6: same
links, same order). On the test tiles both give the links of the survey's
binary: the same members, the same evidence counters, fit parameters and rms equal to float rounding (``RTOL``).
The Python code is the reference and the fallback without the extension: 6x slower than the core on a sparse catalogue
tile (5,004 rows: 1.3 s against 0.2 s), ~400x where many seeds grow (each a Gauss-Newton fit in Python).
"""
import math

import numpy as np

from . import _native, catalog
from .link import AS, to_plane
from .orbit import GM_SUN, centre_ra

F_SEED, F_MERGED, F_U = 1, 2, 4
VE = 0.0176                          # AU / day: the observer's largest speed (orbit + rotation)
SIGFLOOR = 0.07                      # arcsec per axis: astrometric floor (0.05" measured + systematics between exposures)
RDUP = 0.5                           # arcsec: a row with a row of another night this close is stationary, never a seed
EXPMAX = 100000                      # rows: an exposure with more rows in the tile is dropped whole (0: off)
CLUMP, CMIN, CELLS = 5.0, 6, (30.0, 120.0)   # clump mask: factor over the exposure mean, floor, cell sizes ["] (CLUMP 0: off)
MAX_ROWS = 1000000                   # rows after the reductions: a denser tile is not searched (``too_dense``)
RTOL = 1e-9                          # relative difference of p, rms, nrms allowed between the core and _link_py

# The parameters in the order the core reads them; angles in arcsec (converted in ``_vector``).
PAR = dict(gmin=1 / 80, gmax=1 / 25,  # 1 / distance [1/AU]; the box is widened to 0.9 gmin - 1.1 gmax
           dtmax=40.0,                # days: the three seed nights lie within this window
           nmin=4,                    # nights of a link
           dmag=1.0,                  # |V - reference V| (pairs: the anchor's; extension: the link median)
           ktri=3.5,                  # sigmas: pair, three-point and three-night tests
           kext=3.5,                  # sigmas: extension gate (prediction covariance + detection sigma)
           nrms_max=2.0,              # largest sqrt(chi2 / 2N) of a link
           rcap=600.0,                # arcsec: a night whose prediction is worse than this is not searched
           k=8,                       # seed nights: the k nearest (in time) that cover the anchor deeply enough
           maxb=200000, maxc=20000,   # caps on candidate lists per (anchor, night) and (pair, night): counters skipb, skipc
           dtext=60.0,                # days: the extension reaches this far beyond the current arc
           rcov=0.95 * 3600 + 400.0,  # arcsec: an exposure covers the anchor within this (+ vcov |dt|) of its pointing
           vcov=100.0,                # arcsec / day
           dcov=0.5,                  # mag: a covering exposure reaches V_anchor - dcov
           bmargin=1.05,              # margin on the bound-orbit speed limit
           veto=0,                    # 1: drop links failing the completeness / same-night rules (``vet_ok``) in the core
           npass=3, nminu=6,          # extension passes; nights of a link without any night of >= 2 detections
           sigcap=0.3,                # arcsec: largest detection sigma
           dtint=2e-4,                # days: two detections of one night are distinct exposures if farther apart in time
           bcstrong=0,                # 1: the other two seed rows must also be confirmed or uncovered
           rmiss=0.95 * 3600)         # arcsec: exposure footprint radius (completeness, same-night evidence)
_ARCSEC = ("rcap", "rcov", "vcov", "sigcap", "rmiss")
STATS = ("anchors", "pairs", "base", "ctest", "seeds", "seedok", "trial", "raw", "vetoed", "skipb", "skipc", "unique")


def _vector(par):
    p = dict(PAR, **par)
    bad = set(p) - set(PAR)
    if bad:
        raise ValueError(f"unknown dense parameter(s): {', '.join(sorted(bad))}")
    for k in _ARCSEC:
        p[k] = p[k] * AS
    return [float(p[k]) for k in PAR], p


# ---------------------------------------------------------------- row reductions
def exposure_of(mjd, ndet, start, exptime):
    """Index of the exposure (start MJD, exptime [s]) of each catalogue row, or -1: the exposure whose
    [start, start + exptime] holds the row's mjd (2e-4 d slack), else the nearest start or end within 0.002 d
    (0.02 d for rows merged from several detections, whose mjd is a mean)."""
    o = np.argsort(start, kind="stable")
    s, ex = np.asarray(start, float)[o], np.asarray(exptime, float)[o] / 86400
    mjd = np.asarray(mjd, float)
    i = np.searchsorted(s, mjd, "right") - 1
    best, bd = np.full(len(mjd), -1), np.full(len(mjd), np.inf)
    for j in (i, i + 1, i - 1):                       # same order and strict < as the survey's converter
        ok = (j >= 0) & (j < len(s))
        jj = np.clip(j, 0, max(len(s) - 1, 0))
        if not len(s):
            break
        inside = (s[jj] - 2e-4 <= mjd) & (mjd <= s[jj] + ex[jj] + 2e-4)
        d = np.where(inside, 0.0, np.minimum(np.abs(mjd - s[jj]), np.abs(mjd - s[jj] - ex[jj])))
        b = ok & (d < bd)
        best[b], bd[b] = jj[b], d[b]
    lim = np.where(np.nan_to_num(np.asarray(ndet, float), nan=1.0) > 1, 0.02, 0.002)
    return np.where((best >= 0) & (bd <= lim), o[np.maximum(best, 0)], -1)


def expcap(expi, nexp, cap=EXPMAX):
    """Exposures (bool, length nexp) with more than ``cap`` rows (0: none)."""
    return np.bincount(expi, minlength=nexp) > cap if cap else np.zeros(nexp, bool)


def _ckey(expi, ra, dec, s):
    """Packed (scale s, exposure, sky cell of CELLS[s] arcsec) key."""
    g = CELLS[s]
    iy = np.floor((np.asarray(dec) + 90.0) * 3600 / g).astype(np.int64)
    ix = np.floor(np.asarray(ra) * 3600 * np.cos(np.radians((iy + 0.5) * g / 3600 - 90.0)) / g).astype(np.int64)
    return (s << 62) | (np.asarray(expi, np.int64) << 42) | (ix << 21) | iy


def clump(expi, ra, dec, nexp, factor=CLUMP):
    """Rows in over-dense patches of their own exposure -> (bool per row, masked fraction of the exposures' area).
    A cell is masked when it holds more rows of one exposure than max(CMIN, factor x that exposure's mean density x
    the cell area), first in 30" cells, then in 120" cells on the rows left. The mean comes from the occupied 4'
    blocks of the exposure (an underestimate of the area for sparse exposures, where CMIN rules anyway)."""
    bad = np.zeros(len(ra), bool)
    if not factor or not len(ra):
        return bad, 0.0
    m = (1 << 21) - 1
    marea = 0.0
    for s, g in enumerate(CELLS):
        ok = np.flatnonzero(~bad)
        u, inv, c = np.unique(_ckey(expi[ok], np.asarray(ra)[ok] % 360, np.asarray(dec)[ok], s), return_inverse=True,
                              return_counts=True)
        e = (u >> 42) & ((1 << 20) - 1)
        if s == 0:
            blk = np.unique((e << 42) | (((u >> 21) & m) >> 3 << 21) | ((u & m) >> 3))
            area = 64 * g * g * np.bincount(blk >> 42, minlength=nexp)
            mu = np.bincount(expi, minlength=nexp) / np.maximum(area, 1.0)          # rows per arcsec^2
        b = c > np.maximum(CMIN, factor * mu[e] * g * g)
        bad[ok[b[inv.ravel()]]] = True
        marea += b.sum() * g * g
    return bad, float(marea / max(area.sum(), 1.0))


def sigma(fwhm, magerr, cap=PAR["sigcap"]):
    """Per-axis astrometric sigma ["]: floor + centroid error fwhm / (2.355 SNR), SNR = 1.086 / magerr."""
    s = np.sqrt(SIGFLOOR ** 2 + (np.asarray(fwhm) * np.asarray(magerr) / 2.557) ** 2)
    return np.where(np.isfinite(s), np.minimum(s, cap), cap)


def prep(d, ex, ra0, dec0, site="W84", rmiss=PAR["rmiss"]):
    """Rows and exposures -> the core's arrays (rows sorted by night, flags).
    d: ra, dec, mjd, V, night, ndet, sig ["], expi (index into ex); ex: mid (MJD), ra, dec, depth (V limit; -99 for an
    exposure that covers nothing). Rows need a finite V. rmiss: exposure footprint radius ["] for the ``U`` flag."""
    from scipy.spatial import cKDTree
    keep = np.isfinite(d["V"]) & np.isfinite(d["ra"])
    src = np.flatnonzero(keep)
    src = src[np.argsort(d["night"][src], kind="stable")]
    un, night = np.unique(d["night"][src], return_inverse=True)
    night = night.ravel()
    t0 = float(np.floor(d["mjd"][src].mean())) if len(src) else 0.0
    th, E = to_plane(d["ra"][src], d["dec"][src], d["mjd"][src], ra0, dec0, site)
    emjd = np.asarray(ex["mid"], float)
    ok = np.isfinite(emjd)
    eth, eE = to_plane(np.where(ok, ex["ra"], ra0), np.where(ok, ex["dec"], dec0), np.where(ok, emjd, t0), ra0, dec0, site)
    en_night = np.floor(np.where(ok, emjd, 0) - 0.5)
    en = np.searchsorted(un, en_night.astype(np.int64))
    en = np.where(ok & (en < len(un)) & (un[np.minimum(en, max(len(un) - 1, 0))] == en_night) if len(un) else False, en, -1)
    P = dict(x=th[:, 0].copy(), y=th[:, 1].copy(), t=d["mjd"][src] - t0, E=E, sig=np.asarray(d["sig"])[src] * AS,
             V=np.asarray(d["V"])[src].astype(float), night=night.astype(np.int32), exp=np.asarray(d["expi"])[src].astype(np.int32),
             src=src, t0=t0, ra0=ra0, dec0=dec0, nights=un, ecx=eth[:, 0].copy(), ecy=eth[:, 1].copy(),
             et=np.where(ok, emjd, t0) - t0, edep=np.asarray(ex["depth"], float), eE=eE,
             enight=np.asarray(en, np.int64).astype(np.int32))
    n = len(src)
    fl = np.full(n, F_SEED, np.int32)
    if n:
        pr = cKDTree(th / AS).query_pairs(RDUP, output_type="ndarray")
        if len(pr):
            pr = pr[night[pr[:, 0]] != night[pr[:, 1]]]
            fl[np.unique(pr)] &= ~F_SEED
    fl[np.asarray(d["ndet"])[src] >= 2] |= F_MERGED
    cov = np.zeros(n, bool)                        # covered: another deep exposure of the night holds the row
    cut = np.searchsorted(night, np.arange(len(un) + 1))
    for e in np.flatnonzero(P["enight"] >= 0):
        s = slice(cut[P["enight"][e]], cut[P["enight"][e] + 1])
        cov[s] |= ((P["exp"][s] != e) & (np.abs(P["et"][e] - P["t"][s]) > PAR["dtint"]) & (P["edep"][e] >= P["V"][s] + 0.3)
                   & (np.hypot(P["ecx"][e] - P["x"][s], P["ecy"][e] - P["y"][s]) <= rmiss * AS))
    fl[~cov] |= F_U
    P["fl"] = fl
    return P


# ---------------------------------------------------------------- the linker
def link(P, native=None, **par):
    """Links of prepared rows P (``prep``) -> (links, stats). A link: dict(m (row indices of P, sorted), p (alpha, beta,
    alpha-dot, beta-dot, gamma, gamma-dot at tref, in P's tangent frame), tref, nrms, rms ["], nights, tn, found, expn,
    intra_n, intra_c, vmed). native: None = the core if installed, True = require it, False = the Python code."""
    q, _ = _vector(par)
    lib = _native.lib if native is not False else None
    if native and not hasattr(lib, "dense_link"):
        raise RuntimeError("orbitsift-native with dense_link is not installed (pip install ./native)")
    if not len(P["x"]):
        return [], dict.fromkeys(STATS, 0)
    if hasattr(lib, "dense_link"):
        rows = [np.ascontiguousarray(a, float) for a in (P["x"], P["y"], P["t"], P["E"][:, 0], P["E"][:, 1], P["E"][:, 2],
                                                         P["sig"], P["V"])]
        irows = [np.ascontiguousarray(a, np.int32) for a in (P["night"], P["exp"], P["fl"])]
        exps = [np.ascontiguousarray(a, float) for a in (P["ecx"], P["ecy"], P["et"], P["edep"], P["eE"][:, 0], P["eE"][:, 1],
                                                         P["eE"][:, 2])]
        out, st = lib.dense_link(rows, irows, exps, np.ascontiguousarray(P["enight"], np.int32), len(P["nights"]), q)
    else:
        out, st = _link_py(P, q)
    keys = ("m", "p", "tref", "nrms", "rms", "nights", "tn", "found", "expn", "intra_n", "intra_c", "vmed")
    return [dict(zip(keys, (list(l[0]), list(l[1]), *l[2:]))) for l in out], dict(zip(STATS, (int(x) for x in st)))


def vet_ok(l):
    """The survey's completeness and same-night rules on a link's counters: True = passes. Missed: fewer than 70% (and
    at least 2 fewer) of the nights where the fit predicts a deep exposure; unconfirmed: no row confirmed on its night
    although 2 could have been (or 1, with rms >= 0.15")."""
    miss = l["expn"] > 0 and l["found"] < 0.7 * l["expn"] and l["found"] + 1 < l["expn"]
    return not (miss or (l["intra_c"] == 0 and (l["intra_n"] >= 2 or (l["intra_n"] == 1 and l["rms"] >= 0.15))))


def _rho(g):
    return g * math.sqrt(2.0 * GM_SUN * g)       # bound limit of the angular rate [rad / day]


class _Grid:
    """The core's per-night grid (same cell size and indexing), so every candidate list and cap count is the core's."""

    def __init__(self, x, y, lo, hi, bb):
        n = float(max(hi - lo, 1))
        self.cs = min(max(math.sqrt(2.0 * (bb[1] - bb[0]) * (bb[3] - bb[2]) / n), 3.0 * AS), 100.0 * AS)
        self.x0, self.y0 = bb[0], bb[2]
        self.nx, self.ny = int((bb[1] - bb[0]) / self.cs) + 1, int((bb[3] - bb[2]) / self.cs) + 1
        cell = (np.minimum(((y[lo:hi] - bb[2]) / self.cs).astype(np.int64), self.ny - 1) * self.nx
                + np.minimum(((x[lo:hi] - bb[0]) / self.cs).astype(np.int64), self.nx - 1))
        self.idx = lo + np.argsort(cell, kind="stable")
        self.start = np.r_[0, np.cumsum(np.bincount(cell, minlength=self.nx * self.ny))]

    def _span(self, b):
        ia, ib = math.floor((b[0] - self.x0) / self.cs), math.floor((b[1] - self.x0) / self.cs)
        ja, jb = math.floor((b[2] - self.y0) / self.cs), math.floor((b[3] - self.y0) / self.cs)
        if ib < 0 or jb < 0 or ia >= self.nx or ja >= self.ny:
            return None
        return max(ia, 0), min(ib, self.nx - 1), max(ja, 0), min(jb, self.ny - 1)

    def each(self, b):
        """Rows in the cells touching the box [x0, x1, y0, y1]."""
        s = self._span(b)
        if s is None:
            return np.zeros(0, np.int64)
        ia, ib, ja, jb = s
        r = np.arange(ja, jb + 1) * self.nx
        lo, hi = self.start[r + ia], self.start[r + ib + 1]
        return np.concatenate([self.idx[a:b_] for a, b_ in zip(lo, hi)]) if len(r) > 1 else self.idx[lo[0]:hi[0]]

    def count(self, b):
        s = self._span(b)
        if s is None:
            return 0
        ia, ib, ja, jb = s
        r = np.arange(ja, jb + 1) * self.nx
        return int((self.start[r + ib + 1] - self.start[r + ia]).sum())


def _csum(a, axis=0):
    """Sum in index order from 0.0 (as the core's loops add): bit-equal to its sums, unlike np.sum's pairwise one."""
    a = np.asarray(a, float)
    z = np.zeros((1,) + a.shape[1:]) if axis == 0 else None
    return np.cumsum(np.concatenate([z, a]), axis=0)[-1]


def _solve(L, s, rhs):
    """The core's triangular solves of the scaled Cholesky factor L (scales s), Python floats."""
    z = [0.0] * 6
    for a in range(6):
        v = rhs[a] * s[a]
        for k in range(a):
            v -= L[a][k] * z[k]
        z[a] = v / L[a][a]
    for a in range(5, -1, -1):
        v = z[a]
        for k in range(a + 1, 6):
            v -= L[k][a] * z[k]
        z[a] = v / L[a][a]
    return [z[a] * s[a] for a in range(6)]


def _link_py(P, q):
    """The core's algorithm in Python (``native/src/dense.rs``, same operations in the same order where a
    rounding could change a decision) -> (links as the core returns them, counters)."""
    (gmin, gmax, dtmax, nmin, dmag, ktri, kext, nrms_max, rcap, kseed, maxb, maxc, dtext, rcov, vcov, dcov, bmargin, veto,
     npass, nminu, sigcap, dtint, bcstrong, rmiss) = q
    nmin, kseed, maxb, maxc, npass, nminu = (int(v) for v in (nmin, kseed, maxb, maxc, npass, nminu))
    x, y, t, sig, V = (np.ascontiguousarray(P[k], float) for k in ("x", "y", "t", "sig", "V"))
    ex, ey, ez = (np.ascontiguousarray(P["E"][:, k], float) for k in range(3))
    night, exp, fl = (np.asarray(P[k], np.int64) for k in ("night", "exp", "fl"))
    ecx, ecy, et, edep = (np.asarray(P[k], float) for k in ("ecx", "ecy", "et", "edep"))
    eex, eey, eez = (np.asarray(P["eE"][:, k], float) for k in range(3))
    enight = np.asarray(P["enight"], np.int64)
    n, nn = len(x), len(P["nights"])
    if np.any(np.diff(night) < 0):
        raise ValueError("rows must be sorted by night")
    wx, wy = ex - x * ez, ey - y * ez
    ns = np.r_[0, np.cumsum(np.bincount(night, minlength=nn))]
    if np.any(ns[1:] == ns[:-1]):
        raise ValueError("empty night")
    bb = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
    ntm = np.array([_csum(t[ns[k]:ns[k + 1]]) / (ns[k + 1] - ns[k]) for k in range(nn)])
    i0 = np.array([ns[k] + int(np.argmin(t[ns[k]:ns[k + 1]])) for k in range(nn)])
    i1 = np.array([ns[k] + int(np.argmax(t[ns[k]:ns[k + 1]])) for k in range(nn)])
    nexp = [np.flatnonzero(enight == k) for k in range(nn)]
    grids = [_Grid(x, y, ns[k], ns[k + 1], bb) for k in range(nn)]
    glo, ghi = 0.9 * gmin, 1.1 * gmax
    gdm = bmargin * _rho(ghi)
    st = [0] * 12

    def pairwin(i, J):
        """pair (i, J) inside the bound-orbit rate window for some gamma (8 samples + the closest-approach gamma)."""
        dt = np.abs(t[J] - t[i])
        ax, ay = x[J] - x[i], y[J] - y[i]
        bx, by = wx[J] - wx[i], wy[J] - wy[i]
        tol = ktri * np.sqrt(sig[i] * sig[i] + sig[J] * sig[J])
        b2 = bx * bx + by * by
        with np.errstate(divide="ignore", invalid="ignore"):
            gs = np.where(b2 > 0.0, np.clip(-(ax * bx + ay * by) / b2, glo, ghi), glo)
        ok = np.zeros(len(J), bool)
        for k in range(9):
            g = glo + (ghi - glo) * k / 7.0 if k < 8 else gs
            rx, ry = ax + g * bx, ay + g * by
            rg = g * np.sqrt(2.0 * GM_SUN * g) if k == 8 else _rho(g)
            ok |= np.sqrt(rx * rx + ry * ry) <= bmargin * rg * dt + tol
        return ok

    def three(i, m, j):
        f = (t[m] - t[i]) / (t[j] - t[i])
        r0x, r0y = x[m] - x[i] - f * (x[j] - x[i]), y[m] - y[i] - f * (y[j] - y[i])
        r1x, r1y = wx[m] - wx[i] - f * (wx[j] - wx[i]), wy[m] - wy[i] - f * (wy[j] - wy[i])
        r2 = r1x * r1x + r1y * r1y
        g = min(max(-(r0x * r1x + r0y * r1y) / r2, glo), ghi) if r2 > 0.0 else glo
        rx, ry = r0x + g * r1x, r0y + g * r1y
        tol = ktri * math.sqrt(sig[m] * sig[m] + (1.0 - f) * (1.0 - f) * sig[i] * sig[i] + f * f * sig[j] * sig[j])
        return rx * rx + ry * ry <= tol * tol

    def triple(a, b, C):
        """third rows C of the seed (a, b) -> (C kept, gamma, gamma-dot): least |R0 + g R1 + gd R2| over the box."""
        tb, tc = t[b] - t[a], t[C] - t[a]
        f = tc / tb
        r0 = (x[C] - x[a] - f * (x[b] - x[a]), y[C] - y[a] - f * (y[b] - y[a]))
        r1 = (wx[C] - wx[a] - f * (wx[b] - wx[a]), wy[C] - wy[a] - f * (wy[b] - wy[a]))
        r2 = (tc * (x[C] - x[b]), tc * (y[C] - y[b]))
        tol = ktri * np.sqrt(sig[C] * sig[C] + (1.0 - f) * (1.0 - f) * sig[a] * sig[a] + f * f * sig[b] * sig[b])
        n1, n2 = r1[0] * r1[0] + r1[1] * r1[1], r2[0] * r2[0] + r2[1] * r2[1]
        det = r1[0] * r2[1] - r1[1] * r2[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            okd = np.abs(det) > 1e-12 * np.sqrt(n1 * n2)
            g, gd = (-r0[0] * r2[1] + r0[1] * r2[0]) / det, (-r1[0] * r0[1] + r1[1] * r0[0]) / det
            inside = okd & (g >= glo) & (g <= ghi) & (np.abs(gd) <= gdm)
            best = [np.full(len(C), np.inf), np.zeros(len(C)), np.zeros(len(C))]
            for ge in (glo, ghi):
                v = (r0[0] + ge * r1[0], r0[1] + ge * r1[1])
                e = np.where(n2 > 0.0, np.clip(-(v[0] * r2[0] + v[1] * r2[1]) / n2, -gdm, gdm), 0.0)
                qq = (v[0] + e * r2[0]) * (v[0] + e * r2[0]) + (v[1] + e * r2[1]) * (v[1] + e * r2[1])
                s = qq < best[0]
                best[0], best[1], best[2] = np.where(s, qq, best[0]), np.where(s, ge, best[1]), np.where(s, e, best[2])
            for de in (-gdm, gdm):
                v = (r0[0] + de * r2[0], r0[1] + de * r2[1])
                e = np.where(n1 > 0.0, np.clip(-(v[0] * r1[0] + v[1] * r1[1]) / n1, glo, ghi), glo)
                qq = (v[0] + e * r1[0]) * (v[0] + e * r1[0]) + (v[1] + e * r1[1]) * (v[1] + e * r1[1])
                s = qq < best[0]
                best[0], best[1], best[2] = np.where(s, qq, best[0]), np.where(s, e, best[1]), np.where(s, de, best[2])
        keep = inside | (best[0] <= tol * tol)
        return C[keep], np.where(inside, g, best[1])[keep], np.where(inside, gd, best[2])[keep]

    def predc(a, b, g, gd, tc, ec):
        tb = t[b] - t[a]
        f = tc / tb
        ua = (x[a] + g * wx[a], y[a] + g * wy[a])
        ub = (x[b] + g * wx[b] + gd * tb * x[b], y[b] + g * wy[b] + gd * tb * y[b])
        den = 1.0 + gd * tc - g * ec[2]
        return (ua[0] + f * (ub[0] - ua[0]) - g * ec[0]) / den, (ua[1] + f * (ub[1] - ua[1]) - g * ec[1]) / den

    def jac(p, tau, e0, e1, e2, need=True):
        """model (x, y) and its Jacobian rows (k, 6) at time offsets tau (k,), observer (e0, e1, e2)."""
        g = p[4]
        t2 = tau * tau
        c = 0.5 * GM_SUN * g * g * g * t2
        cg = 1.5 * GM_SUN * g * g * t2
        den = 1.0 + p[5] * tau - c - g * e2
        X = (p[0] * (1.0 - c) + p[2] * tau - g * e0) / den
        Y = (p[1] * (1.0 - c) + p[3] * tau - g * e1) / den
        if not need:
            return None, None, X, Y
        jx, jy = np.zeros(tau.shape + (6,)), np.zeros(tau.shape + (6,))
        jx[..., 0] = jy[..., 1] = (1.0 - c) / den
        jx[..., 2] = jy[..., 3] = tau / den
        jx[..., 4], jx[..., 5] = (-p[0] * cg - e0 + X * (cg + e2)) / den, -X * tau / den
        jy[..., 4], jy[..., 5] = (-p[1] * cg - e1 + Y * (cg + e2)) / den, -Y * tau / den
        return jx, jy, X, Y

    def jac1(p, tau, i):
        """``jac`` for one row (or exposure) with Python floats: the same operations."""
        e0, e1, e2 = float(ex[i]), float(ey[i]), float(ez[i])
        g = p[4]
        t2 = tau * tau
        c = 0.5 * GM_SUN * g * g * g * t2
        cg = 1.5 * GM_SUN * g * g * t2
        den = 1.0 + p[5] * tau - c - g * e2
        X = (p[0] * (1.0 - c) + p[2] * tau - g * e0) / den
        Y = (p[1] * (1.0 - c) + p[3] * tau - g * e1) / den
        return ((1.0 - c) / den, 0.0, tau / den, 0.0, (-p[0] * cg - e0 + X * (cg + e2)) / den, -X * tau / den), \
               (0.0, (1.0 - c) / den, 0.0, tau / den, (-p[1] * cg - e1 + Y * (cg + e2)) / den, -Y * tau / den), X, Y

    def fit(m, tref, p, pri, iters):
        """Gauss-Newton -> (p, chi2, factor) or None; ``covariance(factor)`` gives the covariance (only when used)."""
        m = np.asarray(m)
        p = [float(v) for v in p]
        tau, e0, e1, e2, xm, ym = t[m] - tref, ex[m], ey[m], ez[m], x[m], y[m]
        w = 1.0 / (sig[m] * sig[m])
        k = len(m)
        A = np.zeros((k + 1, 43))                   # row 0 stays 0.0: the core's sums start there
        for it in range(iters + 1):
            jx, jy, X, Y = jac(p, tau, e0, e1, e2)
            rx, ry = xm - X, ym - Y
            A[1:, 0] = w * (rx * rx + ry * ry)
            A[1:, 1:7] = w[:, None] * (jx * rx[:, None] + jy * ry[:, None])
            A[1:, 7:] = (w[:, None, None] * (jx[:, :, None] * jx[:, None, :] + jy[:, :, None] * jy[:, None, :])).reshape(k, 36)
            S = A.cumsum(0)[-1].tolist()            # sequential sums, as the core's loops
            chi, gv = S[0], S[1:7]
            nm = [S[7 + 6 * a:13 + 6 * a] for a in range(6)]
            nm[4][4] += 1.0 / (pri[1] * pri[1])
            gv[4] += (pri[0] - p[4]) / (pri[1] * pri[1])
            nm[5][5] += 1.0 / (pri[2] * pri[2])
            gv[5] -= p[5] / (pri[2] * pri[2])
            s = [0.0] * 6
            for a in range(6):
                if nm[a][a] <= 0.0:                 # (a NaN goes on, as in the core)
                    return None
                s[a] = 1.0 / math.sqrt(nm[a][a])
            L = [[0.0] * 6 for _ in range(6)]
            for a in range(6):
                for b in range(a + 1):
                    v = nm[b][a] * s[a] * s[b]
                    for q_ in range(b):
                        v -= L[a][q_] * L[b][q_]
                    if a == b:
                        if v <= 1e-13:
                            return None
                        L[a][a] = math.sqrt(v)
                    else:
                        L[a][b] = v / L[b][b]
            if it == iters:
                return p, chi, (L, s)
            dp = _solve(L, s, gv)
            p = [p[a] + dp[a] for a in range(6)]
        return None

    def covariance(F):
        cov = [[0.0] * 6 for _ in range(6)]
        for a in range(6):
            z = _solve(*F, [1.0 if b == a else 0.0 for b in range(6)])
            for b in range(6):
                cov[b][a] = z[b]
        return cov

    def pcov1(jx, jy, cov):
        """J cov J^T of one point and its largest eigenvalue, summed in the core's order."""
        c11 = c12 = c22 = 0.0
        for a in range(6):
            ca, xa_, ya_ = cov[a], jx[a], jy[a]
            for b in range(6):
                c11 += xa_ * ca[b] * jx[b]
                c12 += xa_ * ca[b] * jy[b]
                c22 += ya_ * ca[b] * jy[b]
        h = 0.5 * (c11 - c22)
        return c11, c12, c22, 0.5 * (c11 + c22) + math.sqrt(h * h + c12 * c12)

    def pcov(jx, jy, cov):
        """``pcov1`` for rows of jx, jy."""
        c11 = c12 = c22 = 0.0
        for a in range(6):
            for b in range(6):
                c11 = c11 + jx[..., a] * cov[a][b] * jx[..., b]
                c12 = c12 + jx[..., a] * cov[a][b] * jy[..., b]
                c22 = c22 + jy[..., a] * cov[a][b] * jy[..., b]
        h = 0.5 * (c11 - c22)
        return c11, c12, c22, 0.5 * (c11 + c22) + np.sqrt(h * h + c12 * c12)

    def vmed(m):
        return float(np.median(V[m]))

    def bound(p, k):
        if not glo <= p[4] <= ghi:
            return False
        lim = k * bmargin * _rho(p[4])
        return p[2] * p[2] + p[3] * p[3] + p[5] * p[5] <= lim * lim

    gm = 0.5 * (gmin + gmax)
    pri = (gm, 0.5 * (gmax - gmin), 0.5 * _rho(gm))

    def grow(a, b, c, g, gd):
        tref = t[a]

        def xy(p, ii):
            return jac(p, t[ii] - tref, ex[ii], ey[ii], ez[ii], need=False)[2:]
        tb = t[b] - tref
        ua = (x[a] + g * wx[a], y[a] + g * wy[a])
        ub = (x[b] + g * wx[b] + gd * tb * x[b], y[b] + g * wy[b] + gd * tb * y[b])
        p = [ua[0], ua[1], (ub[0] - ua[0]) / tb, (ub[1] - ua[1]) / tb, g, gd]
        m = [a, b, c]
        st[4] += 1
        r = fit(m, tref, p, pri, 6)
        if r is None:
            return None
        p, chi, F = r
        if math.sqrt(chi / 6.0) > nrms_max or not bound(p, 1.25):
            return None
        cov = covariance(F)
        es = {int(exp[a]), int(exp[b]), int(exp[c])}
        st[5] += 1
        for _ in range(npass):
            tm = t[m]
            t0_, t1_ = tm.min(), tm.max()
            nts = [k for k in range(nn) if t0_ - dtext <= ntm[k] <= t1_ + dtext]
            nts.sort(key=lambda k: (abs(ntm[k] - tref), k))
            added = False
            for k in nts:
                r0, r1 = i0[k], i1[k]
                jx, jy, xa, ya = jac1(p, float(t[r0] - tref), r0)
                c11, c12, c22, lmax = pcov1(jx, jy, cov)
                if kext * math.sqrt(lmax) > rcap:
                    continue
                rad = min(rcap, kext * math.sqrt(lmax + sigcap * sigcap)) + AS
                _, _, xb, yb = jac1(p, float(t[r1] - tref), r1)
                vm = vmed(m)
                R = grids[k].each([min(xa, xb) - rad, max(xa, xb) + rad, min(ya, yb) - rad, max(ya, yb) + rad])
                R = R[np.abs(V[R] - vm) <= dmag]
                R = R[[int(e_) not in es for e_ in exp[R]]]          # (a member's exposure: the member too)
                if not len(R):
                    continue
                X, Y = xy(p, R)
                rx, ry = x[R] - X, y[R] - Y
                s2 = sig[R] * sig[R]
                a11, a22 = c11 + s2, c22 + s2
                qq = (a22 * rx * rx - 2.0 * c12 * rx * ry + a11 * ry * ry) / (a11 * a22 - c12 * c12)
                okc = (qq <= kext * kext) & (rx * rx + ry * ry <= rcap * rcap)
                R, qq = R[okc], qq[okc]
                fails = 0
                for i in R[np.lexsort((R, qq))].tolist():
                    if int(exp[i]) in es:
                        continue
                    st[6] += 1
                    r = fit(m + [i], tref, p, pri, 3)
                    if r is not None and math.sqrt(r[1] / (2 * (len(m) + 1))) <= nrms_max and glo <= r[0][4] <= ghi:
                        p, cov = r[0], covariance(r[2])
                        m = m + [i]
                        es.add(int(exp[i]))
                        added = True
                    else:
                        fails += 1
                        if fails >= 4:
                            break
            if not added:
                break
        if len(m) < nmin:
            return None
        r = fit(m, tref, p, pri, 6)
        if r is None:
            return None
        p, chi, F = r
        cov = covariance(F)
        nrms = math.sqrt(chi / (2 * len(m)))
        if nrms > nrms_max or not bound(p, 1.0):
            return None
        m = sorted(m)
        ma = np.array(m)
        vm = vmed(ma)
        X, Y = xy(p, ma)
        r2 = float(_csum((x[ma] - X) * (x[ma] - X) + (y[ma] - Y) * (y[ma] - Y)))
        nights = tn = intra_n = intra_c = 0
        for k in np.unique(night[ma]):
            mk = ma[night[ma] == k]
            nights += 1
            multi = len(mk) >= 2
            tn += bool(multi or (fl[mk] & F_MERGED).any())
            e = nexp[k]
            for i in mk:
                if fl[i] & F_MERGED:
                    intra_n += 1
                    intra_c += 1
                    continue
                if ((e != exp[i]) & (np.abs(et[e] - t[i]) > dtint) & (edep[e] > vm + 0.3)
                        & (np.hypot(ecx[e] - x[i], ecy[e] - y[i]) <= rmiss)).any():
                    intra_n += 1
                    intra_c += multi
        rms = math.sqrt(r2 / (2 * len(m))) / AS
        if nights < nmin or (tn == 0 and nights < nminu):
            return None
        t0_, t1_ = t[ma].min(), t[ma].max()
        E_ = np.flatnonzero((et >= t0_ - 5.0) & (et <= t1_ + 5.0) & (edep > vm + 0.3))
        expd = []
        if len(E_):
            jx, jy, X, Y = jac(p, et[E_] - tref, eex[E_], eey[E_], eez[E_])
            lm = pcov(jx, jy, cov)[3]
            for z in np.flatnonzero(~((np.hypot(X - ecx[E_], Y - ecy[E_]) > rmiss) | (np.sqrt(lm) > 5.0 * AS))):
                if enight[E_[z]] not in expd:
                    expd.append(int(enight[E_[z]]))
        un = set(night[ma].tolist())
        found, expn = sum(1 for k in expd if k in un), len(expd)
        if veto and ((expn > 0 and found < 0.7 * expn and found + 1 < expn)
                     or (intra_c == 0 and (intra_n >= 2 or (intra_n == 1 and rms >= 0.15)))):
            st[8] += 1
            return None
        return (m, p, tref, nrms, rms, nights, tn, found, expn, intra_n, intra_c, vm)

    # same-night partners
    vmax = 1.02 * (ghi * VE + bmargin * _rho(ghi))
    seed = (fl & F_SEED) != 0
    part = [np.zeros(0, np.int64)] * n
    for i in np.flatnonzero(seed):
        k = night[i]
        r = vmax * max(t[i1[k]] - t[i], t[i] - t[i0[k]]) + ktri * math.sqrt(2.0) * sigcap + AS
        J = grids[k].each([x[i] - r, x[i] + r, y[i] - r, y[i] + r])
        J = J[(J != i) & (exp[J] != exp[i]) & seed[J] & (np.abs(t[J] - t[i]) >= dtint) & (np.abs(V[J] - V[i]) <= dmag)]
        if len(J):
            part[i] = np.sort(J[pairwin(i, J)])
    strong_d = ((fl & (F_MERGED | F_U)) != 0) | np.array([len(p_) > 0 for p_ in part], bool)
    tolm = ktri * math.sqrt(3.0) * sigcap + 2.0 * AS
    links = []
    for a in range(n):
        is_t = bool(fl[a] & F_MERGED) or len(part[a]) > 0
        if not seed[a] or not (is_t or fl[a] & F_U):
            continue
        st[0] += 1
        strong = (not is_t) or bool(bcstrong)
        na = night[a]
        nl, lo, hi = [], na - 1, na + 1
        while len(nl) < kseed:
            dl = abs(ntm[lo] - t[a]) if lo >= 0 else math.inf
            dh = abs(ntm[hi] - t[a]) if hi < nn else math.inf
            if min(dl, dh) > dtmax:
                break
            if dl <= dh:
                k, lo = lo, lo - 1
            else:
                k, hi = hi, hi + 1
            e = nexp[k]
            if ((edep[e] >= V[a] - dcov) & (np.hypot(ecx[e] - x[a], ecy[e] - y[a]) <= rcov + vcov * np.abs(et[e] - t[a]))).any():
                nl.append(k)
        okv = seed & (np.abs(V - V[a]) <= dmag) & (strong_d | (not strong))
        for bi, nb in enumerate(nl):
            bb_ = [math.inf, -math.inf, math.inf, -math.inf]
            for r in (i0[nb], i1[nb]):
                dt, e = abs(t[r] - t[a]), (ex[r], ey[r], ez[r])
                rad = 1.05 * bmargin * _rho(ghi) * dt / (1.0 - ghi * abs(e[2])) + tolm + 3.0 * AS
                for g in (glo, 0.5 * (glo + ghi), ghi):
                    den = 1.0 - g * e[2]
                    cx = (x[a] * (1.0 - g * ez[a]) + g * (ex[a] - e[0])) / den
                    cy = (y[a] * (1.0 - g * ez[a]) + g * (ey[a] - e[1])) / den
                    bb_ = [min(bb_[0], cx - rad), max(bb_[1], cx + rad), min(bb_[2], cy - rad), max(bb_[3], cy + rad)]
            if grids[nb].count(bb_) > maxb:
                st[9] += 1
                continue
            B = grids[nb].each(bb_)
            st[1] += len(B)
            B = B[okv[B]]
            B = B[pairwin(a, B)] if len(B) else B
            if not (fl[a] & F_MERGED) and len(part[a]):
                B = np.array([b for b in B if any(three(a, int(q_), int(b)) for q_ in part[a])], np.int64)
            st[2] += len(B)
            for nc in nl[bi + 1:]:
                if abs(ntm[nc] - ntm[nb]) > dtmax:
                    continue
                gr, r0, r1 = grids[nc], i0[nc], i1[nc]
                ends = [(t[r0] - t[a], (ex[r0], ey[r0], ez[r0])), (t[r1] - t[a], (ex[r1], ey[r1], ez[r1]))]
                for b in B:
                    pa, pb = predc(a, b, glo, 0.0, *ends[0]), predc(a, b, ghi, 0.0, *ends[0])
                    h = float(np.hypot(pa[0] - pb[0], pa[1] - pb[1]))
                    v = h / (4.0 * gr.cs)
                    ns_ = 1 if v != v else 64 if v > 64 else max(1, math.ceil(v))
                    cs, cnt = [], 0
                    for s in range(ns_):
                        box = [math.inf, -math.inf, math.inf, -math.inf]
                        for gg in (glo + (ghi - glo) * s / ns_, glo + (ghi - glo) * (s + 1) / ns_):
                            for gd in (-gdm, gdm):
                                for tc, ec in ends:
                                    qx, qy = predc(a, b, gg, gd, tc, ec)
                                    box = [min(box[0], qx - tolm), max(box[1], qx + tolm), min(box[2], qy - tolm), max(box[3], qy + tolm)]
                        cnt += gr.count(box)
                        if cnt > maxc:
                            break
                        cs.append(gr.each(box))
                    if cnt > maxc:
                        st[10] += 1
                        continue
                    C = np.unique(np.concatenate(cs)) if cs else np.zeros(0, np.int64)
                    st[3] += len(C)
                    C = C[okv[C]]
                    if not len(C):
                        continue
                    for c, g, gd in zip(*triple(a, b, C)):
                        lk = grow(a, int(b), int(c), float(g), float(gd))
                        if lk is not None:
                            st[7] += 1
                            links.append(lk)
    uniq = {}
    for lk in sorted(links, key=lambda lk: (lk[0], lk[2])):
        uniq.setdefault(tuple(lk[0]), lk)
    st[11] = len(uniq)
    keep, owner = [], {}
    for lk in sorted(uniq.values(), key=lambda lk: (-lk[5], -len(lk[0]), lk[3], lk[0])):
        cnt = {}
        for i in lk[0]:
            for k in owner.get(i, ()):
                cnt[k] = cnt.get(k, 0) + 1
        if any(v >= 2 for v in cnt.values()):
            continue
        for i in lk[0]:
            owner.setdefault(i, []).append(len(keep))
        keep.append(lk)
    return keep, st


# ---------------------------------------------------------------- a catalogue tile
def link_tile(d, ex, ra0, dec0, site="W84", dist_min=25.0, dist_max=80.0, expmax=EXPMAX, clump_factor=CLUMP,
              max_rows=None, native=None, **par):
    """The dense linker on catalogue rows d (``catalog.detections``: ra, dec, mjd, V, night, ndet, fwhm, flags, bmag, id)
    and the DECam exposures ex (``catalog.exposures``) -> (links in ``link.link_detections`` format plus the evidence
    counters, info). As in the survey's production: rows with flags > 1 or a band magnitude brighter than 20 are dropped,
    rows are given an exposure (``exposure_of``; rows of no DECam exposure are dropped), then ``expcap`` and ``clump``.
    Rows that name their exposure (d["exp"], names of ex["name"]: tables with several detectors exposed at one time, as
    ``rubin`` makes) keep it; give such a table its footprint radius as rmiss and rcov [arcsec].
    info: rows at each step, exposures dropped, masked area, ``too_dense`` (more than max_rows left: nothing linked),
    the core's counters."""
    max_rows = MAX_ROWS if max_rows is None else max_rows
    n0 = len(d["ra"])
    start = np.asarray(ex["mjd"], float)
    if "exp" in d:
        pos = {str(n): i for i, n in enumerate(ex["name"])}
        expi = np.array([pos.get(str(n), -1) for n in d["exp"]], int)
    else:
        expi = exposure_of(d["mjd"], d["ndet"], start, ex["exptime"]) if n0 else np.zeros(0, int)
    used = np.zeros(len(start), bool)
    used[expi[expi >= 0]] = True                       # exposures of any row: their coverage counts
    cut = (np.nan_to_num(np.asarray(d["flags"], float)) <= 1) & ~(np.asarray(d["bmag"], float) < 20)
    sel = np.flatnonzero((expi >= 0) & cut)
    nexp = len(start)
    big = expcap(expi[sel], nexp, expmax)
    sel = sel[~big[expi[sel]]]
    bad, marea = clump(expi[sel], d["ra"][sel], d["dec"][sel], nexp, clump_factor)
    sel = sel[~bad]
    info = dict(rows=n0, rows_cut=int((~cut).sum()), rows_with_exposure=int((expi >= 0).sum()), exposures=int(used.sum()), exposures_dropped=int(big.sum()),
                rows_after_cap=int(len(sel) + bad.sum()), rows_masked=int(bad.sum()), masked_area_frac=round(marea, 5),
                rows_linked=int(len(sel)), too_dense=len(sel) > max_rows)
    if info["too_dense"] or not len(sel):
        return [], info
    depth = catalog.vlimit(ex)
    dep = np.where(np.isfinite(depth), depth, np.nanmedian(depth) if np.isfinite(depth).any() else 23.0)
    dep[big] = -99.0                                   # dropped exposures cover nothing
    e = np.flatnonzero(used)                           # the exposures of the tile's rows
    lut = np.full(nexp, -1)
    lut[e] = np.arange(len(e))
    d95 = np.where(np.isfinite(ex["depth"]), ex["depth"], 23.0)[expi[sel]]
    bm = np.where(np.isfinite(d["bmag"][sel]), d["bmag"][sel], d95)
    magerr = np.minimum(0.217 * 10 ** (0.4 * (bm - d95)), 0.5)
    rows = dict(ra=d["ra"][sel], dec=d["dec"][sel], mjd=d["mjd"][sel], V=d["V"][sel], night=d["night"][sel],
                ndet=d["ndet"][sel], sig=sigma(d["fwhm"][sel], magerr), expi=lut[expi[sel]])
    exs = dict(mid=start[e] + np.asarray(ex["exptime"], float)[e] / 2 / 86400, ra=np.asarray(ex["ra"])[e],
               dec=np.asarray(ex["dec"])[e], depth=dep[e])
    P = prep(rows, exs, ra0, dec0, site, par.get("rmiss", PAR["rmiss"]))
    raw, stats = link(P, native=native, **dict(par, gmin=1 / dist_max, gmax=1 / dist_min))
    info["stats"] = stats
    out = []
    for lk in raw:
        s = sel[P["src"][lk["m"]]]
        out.append(dict(n=len(s), nights=int(lk["nights"]), dist_au=float(1 / lk["p"][4]), rms=float(lk["rms"]),
                        nrms=float(lk["nrms"]), ra=centre_ra(d["ra"][s]), dec=float(np.mean(d["dec"][s])), V=float(lk["vmed"]),
                        ids=[str(v) for v in d["id"][s]], tn=int(lk["tn"]), found=int(lk["found"]), expn=int(lk["expn"]),
                        intra_n=int(lk["intra_n"]), intra_c=int(lk["intra_c"]), vet_ok=vet_ok(lk),
                        det=[[float(d["ra"][k]), float(d["dec"][k]), float(d["mjd"][k]), float(d["V"][k])] for k in s]))
    return out, info
