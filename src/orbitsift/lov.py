"""Archive search along the line of variations (``orbitsift lov``): other seasons of a short-arc object in detection
catalogues.

The orbit uncertainty of an arc of days to weeks is close to one-dimensional: a valley in (distance, radial velocity).
The line of variations (LOV) follows it: a coordinate s along the long axis of the linear (r, vr) error ellipse of the
fit, the other five parameters (sky offset, tangential velocity, the perpendicular (r, vr) coordinate) refitted at each
s, from the best fit outwards until dchi2 > 16 x scale (scale = max(1, chi2/dof)), the orbit is unbound or r < 2 AU.

  1. the LOV, densified by linear state interpolation (<= 20" between neighbours at every searched epoch); its width
     from Gaussian draws of the five free parameters at ~40 nodes, per night: across tolerance = clip(q99 + 0.5",
     1.5", 60"), and the error of s;
  2. stage A: detections (any catalogue, through ``sources``) within the across tolerance of the LOV at their own
     epoch and within 0.8 mag of the magnitude predicted at their s; nights within 0.45 d of an arc point are skipped;
  3. stage B: candidates with overlapping s windows form groups; every member of a group with >= 2 nights seeds a
     6-parameter refit from the LOV state at its s, grown greedily with members within 4" of the refit prediction (one
     per exposure; accepted while bound, rms <= 0.2" and every added point <= 0.6"); a hit is grown once more over all
     candidates;
  4. the rules (pre-registered): a *hit* has >= 2 nights in one season other than the arc's own, or >= 3 such nights in
     all; a *strong* hit has >= 3 new-season nights over >= 2 seasons, or >= 4, and magnitude offsets within 1.2 mag of
     each other. Seasons are counted from the arc's mid-time, split half a year from it;
  5. controls: the same search for the arc rotated by +3, -3, +6, -6 deg about the ecliptic pole (the best fit rotated,
     the real residuals added). A target whose controls give a strong hit is not clean;
  6. a catalogue hit is a locator: ``verify`` measures each point on its own image at a leave-one-out prediction, and
     ``leave_one_season_out`` checks that every season is predicted by the others.

Detections come through a small interface, so any catalogue works: a *source* is a callable ``source(box, mjd0, mjd1)``
-> dict of equal-length arrays with the keys of ``FIELDS`` (``site`` optional), for a sky box (ra0, ra1, dec0, dec1)
[deg] of the 1 x 1 deg tile grid (``tiles.tile``) and a UTC MJD range. ``nsc`` is the built-in source (NSC DR2).
"""
import numpy as np
from scipy.spatial import cKDTree

from . import catalog, orbit, tiles
from .precovery import COLOUR

RULES = dict(dchi=16.0, spacing=20.0, ndraw=24, tol_min=1.5, tol_add=0.5, meas=0.3, tol_max=60.0, magtol=0.8, night=0.45,
             sig_cat=0.15, rms_max=0.2, res_max=0.6, link=4.0, dmag_spread=1.2)
CONTROLS = {1: 3.0, 2: -3.0, 3: 6.0, 4: -6.0}          # control k: rotation about the ecliptic pole [deg]
FIELDS = ("mjd", "ra", "dec", "sig", "mag", "band", "exposure")   # mjd: UTC mid-exposure; sig ["]; mag nan if none
IMAGE = dict(snr=5.0, cat_sep=1.0, loo_min=1.0, r_min=2.0, r_max=6.0, controls=24, ctl_frac=0.1)


def night(mjd):
    return np.floor(np.asarray(mjd) - 0.5).astype(int)


def season(mjd, tmid):
    """Season relative to the arc (0 = its own), split half a year from its mid-time ``tmid`` (UTC MJD)."""
    return np.floor((np.asarray(mjd) - tmid + 182.6) / 365.25).astype(int)


def seasons(mjd, gap=120.0):
    """Season labels of time-sorted or unsorted UTC MJDs: a new season after a gap > ``gap`` days (an opposition across
    New Year stays one season), labelled by the calendar year of its first row."""
    mjd = np.asarray(mjd, float)
    o = np.argsort(mjd)
    first = np.r_[True, np.diff(mjd[o]) > gap]
    year = np.floor((mjd[o] - 51544.5) / 365.25 + 2000).astype(int)       # calendar year to a day
    lab = np.empty(len(mjd), int)
    lab[o] = year[first][np.cumsum(first) - 1]
    return lab


def _sep(a1, d1, a2, d2):
    return np.hypot(((np.asarray(a1) - a2 + 180) % 360 - 180) * np.cos(np.radians(d2)), np.asarray(d1) - d2) * 3600


def _arc(mjd, ra, dec, sigma, site):
    return orbit.Arc(mjd, ra, dec, sigma, site)


def _sub(arc, m):
    """The rows m of an arc, with its reference (states at the same t0)."""
    return orbit.Arc(arc.mjd[m], arc.ra[m], arc.dec[m], arc.sigma[m], arc.site[m], ref=arc.ref)


def _local(arc, x0, v0):
    """Orbit of ``arc`` by a free 6-parameter fit from the state (x0, v0) at its t0, or None if unbound."""
    p, _ = arc.fit6(arc.to_p6(np.asarray(x0), np.asarray(v0)))
    o2 = orbit._orbit(arc, p)
    return o2 if o2.bound else None


def _rotz(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return orbit.ECL.T @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ orbit.ECL


def control_arc(arc, deg, o):
    """The arc rotated by ``deg`` about the ecliptic pole: its best fit ``o`` rotated, the residuals added (same times,
    sites, sigmas; the rotated fit is its best fit, at the same t0)."""
    R = _rotz(deg)
    ra, dec = orbit.radec(R @ o.x0, R @ o.v0, o.t0, arc.jd, arc.obs)
    dec = dec[0] - o.residuals[:, 1] / 3600
    return _arc(arc.mjd, (ra[0] - o.residuals[:, 0] / 3600 / np.cos(np.radians(dec))) % 360, dec, arc.sigma, arc.site)


# ---------------------------------------------------------------- the line of variations
class LOV:
    """Nodes along the LOV of ``orb`` (the fit of ``arc``): dicts s, p (the 5 free parameters), chi2, jac, x, v, r."""

    def __init__(self, arc, orb, dchi=RULES["dchi"]):
        self.arc, self.orb = arc, orb
        self.scale = max(1.0, orb.chi2 / max(1, 2 * len(arc) - 6))
        x, v, r0 = orb.x0, orb.v0, orb.r
        vr0 = x @ v / r0
        J = np.zeros((2, 6))
        J[0, :3], J[1, :3], J[1, 3:] = x / r0, (v - vr0 * x / r0) / r0 * 1e3, x / r0 * 1e3
        lam, E = np.linalg.eigh(J @ orb.cov @ J.T)
        self.c0, self.el, self.es = np.array([r0, vr0 * 1e3]), E[:, 1], E[:, 0]      # long, short axis (AU, 1e-3 AU/d)
        self.sig_long = float(np.sqrt(max(lam[1], 1e-12)))
        self.nodes = self._walk(dchi)

    def state(self, p, s):
        r, vr = self.c0 + self.el * s + self.es * p[4]
        return self.arc.state(p[:4], r, vr)

    def node(self, s, p0):
        k = self.arc._lsq(lambda p: self.state(p, s), p0, 200)
        x0, v0 = self.state(k.x, s)
        return dict(s=float(s), p=k.x, chi2=2 * k.cost, jac=k.jac, x=x0, v=v0, bound=orbit.is_bound(x0, v0), r=float(np.linalg.norm(x0)))

    def _walk(self, dchi):
        o = self.orb
        n0 = self.node(0.0, np.r_[self.arc.fit_node(o.r, o.x0 @ o.v0 / o.r * 1e3).q, 0.0])
        cmin, lim = min(n0["chi2"], o.chi2), dchi * self.scale
        out = [n0]
        for sgn in (1, -1):
            s, p, ds, prev = 0.0, n0["p"], 0.25 * self.sig_long, n0
            for _ in range(600):
                nd = self.node(s + sgn * ds, p)
                if not nd["bound"] or nd["r"] < 2.0 or nd["chi2"] - cmin > lim:
                    if ds > 0.02 * self.sig_long:
                        ds /= 4
                        continue
                    break
                dc = abs(nd["chi2"] - prev["chi2"])
                out.append(nd)
                s, p, prev = nd["s"], nd["p"], nd
                ds *= 0.7 if dc > 1.0 else (1.5 if dc < 0.25 else 1.0)
        out.sort(key=lambda d: d["s"])
        self.cmin = min(d["chi2"] for d in out)
        return out

    def states(self):
        return np.array([np.r_[d["x"], d["v"]] for d in self.nodes]), np.array([d["s"] for d in self.nodes])

    def dense(self, jd, ob, spacing=RULES["spacing"]):
        """Densified states (M, 6) and s (M,): adjacent sky positions <= ``spacing``" apart at every jd (JD TDB, observer
        positions ob)."""
        S, s = self.states()
        U = orbit.unit(*orbit.radec(S[:, :3], S[:, 3:], self.orb.t0, jd, ob))                 # (N, m, 3)
        sep = np.degrees(np.arccos(np.clip((U[1:] * U[:-1]).sum(-1), -1, 1))).max(1) * 3600
        k = np.maximum(1, np.ceil(sep / spacing)).astype(int)
        i = np.repeat(np.arange(len(k)), k)                                                   # segment of each new state
        f = (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k) + 1) / np.repeat(k, k)
        return np.r_[S[:1], S[i] + f[:, None] * (S[i + 1] - S[i])], np.r_[s[:1], s[i] + f * (s[i + 1] - s[i])]

    def draws(self, ndraw=RULES["ndraw"], seed=3):
        """(states (K, 6), s of their node (K,)): ``ndraw`` Gaussian draws of the 5 free parameters at ~40 nodes."""
        rng = np.random.default_rng(seed)
        X, s = [], []
        for i in np.unique(np.linspace(0, len(self.nodes) - 1, 40).round().astype(int)):
            d = self.nodes[i]
            for p in rng.multivariate_normal(d["p"], np.linalg.pinv(d["jac"].T @ d["jac"]) * self.scale, ndraw):
                x0, v0 = self.state(p, d["s"])
                if orbit.is_bound(x0, v0):
                    X.append(np.r_[x0, v0])
                    s.append(d["s"])
        return np.array(X).reshape(-1, 6), np.array(s)

    def summary(self):
        el = [orbit.elements(d["x"], d["v"]) for d in self.nodes]
        rng = lambda v: [float(min(v)), float(max(v))]
        return dict(n_nodes=len(self.nodes), s_range=rng([d["s"] for d in self.nodes]), sig_long=self.sig_long, scale=self.scale,
                    chi2_best=self.cmin, r_range=rng([d["r"] for d in self.nodes]), a_range=rng([e["a"] for e in el]),
                    q_range=rng([e["a"] * (1 - e["e"]) for e in el]), i_range=rng([e["i"] for e in el]))


def project(Up, sp, Uq):
    """Polyline Up (M, 3) of unit vectors with coordinate sp (M,); points Uq (N, 3) -> distance to the polyline ["] and
    the s of the nearest point on it (N,). A point beyond an end is measured from the end."""
    i = cKDTree(Up).query(Uq)[1]
    best_d, best_s = np.full(len(Uq), np.inf), np.zeros(len(Uq))
    for j0 in (i - 1, i):
        j0 = np.clip(j0, 0, len(Up) - 2)
        A, AB = Up[j0], Up[j0 + 1] - Up[j0]
        t = np.clip(((Uq - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-30), 0, 1)
        F = A + t[:, None] * AB
        d = np.linalg.norm(Uq - F, axis=1) / np.maximum(np.linalg.norm(F, axis=1), 1e-12)
        m = d < best_d
        best_d[m], best_s[m] = d[m], (sp[j0] + t * (sp[j0 + 1] - sp[j0]))[m]
    return np.degrees(best_d) * 3600, best_s


def _radec_chunks(X, t0, jd, ob, n=64):
    """Unit vectors (M, m, 3) of states X (M, 6) at m epochs, in chunks of n epochs."""
    return np.concatenate([orbit.unit(*orbit.radec(X[:, :3], X[:, 3:], t0, jd[k:k + n], ob[k:k + n]))
                           for k in range(0, len(jd), n)], 1) if len(jd) else np.zeros((len(X), 0, 3))


def widths(L, XD, sD, jd, ob, rules=RULES):
    """Per epoch: across tolerance ["], s window and d(position)/ds ["/unit s] from the node draws."""
    Xd, sd = L.draws(rules["ndraw"])
    Ud, Uw = _radec_chunks(XD, L.orb.t0, jd, ob), _radec_chunks(Xd, L.orb.t0, jd, ob)
    tol, sw = np.zeros(len(jd)), np.zeros(len(jd))
    for m in range(len(jd)):
        a, s = project(Ud[:, m], sD, Uw[:, m])
        inn = (s > sD[0]) & (s < sD[-1])                     # draws beyond the LOV ends lie along it, not across
        a99 = float(np.percentile(a[inn] if inn.sum() > 20 else a, 99))
        tol[m] = min(max(rules["tol_min"], a99 + rules["tol_add"]), rules["tol_max"])
        g = np.degrees(np.arccos(np.clip((Ud[1:, m] * Ud[:-1, m]).sum(-1), -1, 1))) * 3600 / np.maximum(np.diff(sD), 1e-30)
        sw[m] = float(np.percentile(np.abs(s - sd), 99)) + rules["meas"] / max(float(np.median(g)), 1e-9)
    return tol, sw


def abs_mag(arc, orb, mags):
    """Median r-band absolute magnitude of the arc's (mag, band) rows (TNO colours, ``precovery.COLOUR``), or None."""
    x = orbit.kepler(orb.x0, orb.v0, arc.jd - orb.t0)[0]
    h = [m - COLOUR.get(b, 0.0) - 5 * np.log10(np.linalg.norm(p) * np.linalg.norm(p - o))
         for (m, b), p, o in zip(mags or [], x, arc.obs) if m is not None and np.isfinite(m)]
    return float(np.median(h)) if h else None


# ---------------------------------------------------------------- detections
def nsc(box, mjd0, mjd1, sigma=0.15):
    """Built-in source: NSC DR2 single-night objects of a tile box (``catalog.orphan_arrays``, cached; the precovery
    cuts), each matched to its DECam exposure (|mjd - exposure start| < 0.003 d) for the mid-exposure time, band and
    magnitude in that band."""
    O = catalog.orphan_arrays(box)
    ok = (0.7 <= O["fwhm"]) & (O["fwhm"] <= 3.0) & (O["flags"] < 4) & ~O["static"] & (O["mjd"] >= mjd0 - 1) & (O["mjd"] <= mjd1 + 1)
    ex = catalog.exposures(box)
    if not ok.any() or not len(ex["mjd"]):
        return dict({k: np.zeros(0) for k in ("mjd", "ra", "dec", "sig", "mag")}, band=np.zeros(0, str), exposure=np.zeros(0, str))
    o = np.argsort(ex["mjd"])
    em = ex["mjd"][o]
    j = np.clip(np.searchsorted(em, O["mjd"]), 1, len(em) - 1)
    j = np.where(np.abs(O["mjd"] - em[j - 1]) < np.abs(O["mjd"] - em[j]), j - 1, j)
    ok &= np.abs(O["mjd"] - em[j]) < 0.003
    e = o[j[ok]]
    band = ex["filt"][e]
    mag = np.full(len(e), np.nan)
    for b, col in catalog.MAG_COLUMNS.items():
        m = band == b
        mag[m] = O[col][ok][m]
    mid = ex["mjd"][e] + ex["exptime"][e] / 2 / 86400
    keep = (mid >= mjd0) & (mid <= mjd1)
    return dict(mjd=mid[keep], ra=O["ra"][ok][keep] % 360, dec=O["dec"][ok][keep], sig=np.full(keep.sum(), sigma), mag=mag[keep],
                band=band[keep], exposure=ex["name"][e][keep])


def _tiles(L, start, end, site, step=2.0, spacing=360.0):
    """Tiles the LOV crosses between two UTC MJDs (a 2-day grid; LOV points <= 0.1 deg apart, inside the tiles' 0.15 deg
    margin) -> {tile id: tile}."""
    mj = np.arange(start, end + step, step)
    jd, ob = orbit.observer(mj, site)
    X, _ = L.dense(jd, ob, spacing)
    ra, dec = orbit.radec(X[:, :3], X[:, 3:], L.orb.t0, jd, ob)
    ids = np.unique(np.c_[np.floor(ra.ravel() % 360), np.floor(np.minimum(dec.ravel(), 89.999))], axis=0)
    out = {}
    for a, d in ids:
        t = tiles.tile(a + 0.5, d + 0.5)
        out[t["id"]] = t
    return out


def detections(L, sources, start, end, site="W84", cache=None, log=print):
    """Every detection of every source in the tiles the LOV crosses, de-duplicated (overlapping tiles: same source,
    exposure and position to 0.05"). ``cache`` (a dict, shared between calls) keeps loaded tiles by (source name, tile
    id, range): one source's tile is never served for another's."""
    cache = {} if cache is None else cache
    T = _tiles(L, start, end, site)
    parts = []
    for name, src in sources.items():
        for tid, t in sorted(T.items()):
            key = (name, tid, float(start), float(end))
            if key not in cache:
                cache[key] = {k: np.asarray(v) for k, v in src(tuple(t["box"]), start, end).items()}
            d = cache[key]
            n = len(d["mjd"])
            parts.append(dict(d, source=np.full(n, name, object), site=np.asarray(d.get("site", np.full(n, site)), object)))
    log(f"  {len(T)} tiles x {len(sources)} source(s)")
    if not parts:
        return None
    D = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS + ("source", "site")}
    D["exposure"] = D["exposure"].astype(str)
    key = np.char.add(np.char.add(D["source"].astype(str), "|"), D["exposure"])
    _, u = np.unique(np.c_[np.unique(key, return_inverse=True)[1], np.round(D["ra"] * 72000), np.round(D["dec"] * 72000)],
                     axis=0, return_index=True)
    return {k: v[np.sort(u)] for k, v in D.items()}


# ---------------------------------------------------------------- stage A
def stage_a(arc, orb, L, D, H=None, rules=RULES, log=print):
    """Candidates: detections within the across tolerance of the LOV at their epoch and the magnitude window."""
    if D is None or not len(D["mjd"]):
        return [], {}
    am = np.sort(arc.mjd)
    j = np.clip(np.searchsorted(am, D["mjd"]), 1, len(am) - 1)
    far = np.minimum(np.abs(D["mjd"] - am[j - 1]), np.abs(D["mjd"] - am[j])) >= rules["night"]
    D = {k: v[far] for k, v in D.items()}
    ekey = np.char.add(np.char.add(D["source"].astype(str), "|"), D["exposure"])
    ue, first, inv = np.unique(ekey, return_index=True, return_inverse=True)
    if not len(ue):
        return [], {}
    # exposure epochs (per site), one per night for the widths and the densification
    emjd, esite = D["mjd"][first], D["site"][first]
    ejd, eob = np.zeros(len(ue)), np.zeros((len(ue), 3))
    for s in set(esite.tolist()):
        m = esite == s
        ejd[m], eob[m] = orbit.observer(emjd[m], s)
    en = night(emjd)
    _, wn = np.unique(en, return_index=True)
    XD, sD = L.dense(ejd[wn], eob[wn], rules["spacing"])
    # coarse pass, all detections at once: distance to the LOV sampled every 0.1 deg at their own epoch
    XC, _ = L.dense(ejd[wn], eob[wn], 360.0)
    Uq = orbit.unit(D["ra"], D["dec"])
    near = np.zeros(len(Uq), bool)
    lim = np.cos(np.radians((180.0 + rules["tol_max"] + 30.0) / 3600))                     # half step + tolerance + slack
    order = np.argsort(inv, kind="stable")                                                 # detections by exposure
    bound = np.searchsorted(inv[order], np.arange(len(ue) + 1))
    step = max(1, int(4e6 // max(1, len(XC))))                                             # ~100 MB per einsum block
    for e0 in range(0, len(ue), 512):
        e1 = min(e0 + 512, len(ue))
        UC = _radec_chunks(XC, orb.t0, ejd[e0:e1], eob[e0:e1])                             # (n_c, exposures, 3)
        q = order[bound[e0]:bound[e1]]
        for k in range(0, len(q), step):
            qq = q[k:k + step]
            near[qq] = np.einsum("cnk,nk->cn", UC[:, inv[qq] - e0], Uq[qq]).max(0) > lim
    sel = np.unique(inv[near])
    log(f"  stage A: {len(ue)} exposures, {len(Uq)} detections, {near.sum()} near the LOV on {len(sel)} exposures; "
        f"dense LOV {len(sD)} states")
    if not len(sel):
        return [], dict(n_exposures=len(ue), n_detections=len(Uq), n_dense=len(sD))
    tol_n, sw_n = widths(L, XD, sD, ejd[wn], eob[wn], rules)
    W = {int(n): (a, w) for n, a, w in zip(en[wn], tol_n, sw_n)}
    tmid = 0.5 * (arc.mjd.min() + arc.mjd.max())
    cands = []
    qi = order[near[order]]
    lo = np.searchsorted(inv[qi], sel)
    hi = np.searchsorted(inv[qi], sel, "right")
    for c0 in range(0, len(sel), 64):
        E = sel[c0:c0 + 64]
        UD = _radec_chunks(XD, orb.t0, ejd[E], eob[E])
        for n, e in enumerate(E):
            q = qi[lo[c0 + n]:hi[c0 + n]]
            tol, sw = W[int(en[e])]
            acr, s = project(UD[:, n], sD, Uq[q])
            m = acr <= tol
            if m.any():
                cands.append((q[m], acr[m], s[m], np.full(m.sum(), tol), np.full(m.sum(), sw), np.full(m.sum(), e)))
    if not cands:
        return [], dict(n_exposures=len(ue), n_detections=len(Uq), n_near=int(near.sum()), n_dense=len(sD))
    q, acr, s, tol, sw, e = (np.concatenate(z) for z in zip(*cands))
    dm = np.full(len(q), np.nan)
    if H is not None:                                    # magnitude at the nearest dense state, at the detection's epoch
        ia = np.clip(np.searchsorted(sD, s), 0, len(sD) - 1)
        x = orbit.kepler(XD[ia, :3], XD[ia, 3:], (ejd[e] - orb.t0)[:, None], rows=True)[:, 0]
        pred = H + np.array([COLOUR.get(b, 0.0) for b in D["band"][q]]) + 5 * np.log10(np.linalg.norm(x, axis=1) * np.linalg.norm(x - eob[e], axis=1))
        dm = D["mag"][q] - pred
        keep = ~(np.abs(dm) > rules["magtol"])          # no magnitude: kept
        q, acr, s, tol, sw, e, dm = q[keep], acr[keep], s[keep], tol[keep], sw[keep], e[keep], dm[keep]
    out = [dict(e=int(ee), source=str(D["source"][qq]), exposure=str(D["exposure"][qq]), mid=float(D["mjd"][qq]), site=str(D["site"][qq]),
                ra=float(D["ra"][qq]), dec=float(D["dec"][qq]), mag=float(D["mag"][qq]), band=str(D["band"][qq]),
                dm=None if not np.isfinite(d_) else float(d_), across=float(a_), s=float(s_), tol=float(t_), sw=float(w_),
                night=int(night(D["mjd"][qq])), season=int(season(D["mjd"][qq], tmid)))
           for qq, a_, s_, t_, w_, ee, d_ in zip(q, acr, s, tol, sw, e, dm)]
    sea = {}
    for k in sel:
        z = sea.setdefault(int(season(emjd[k], tmid)), [0, set(), 0.0])
        z[0] += 1
        z[1].add(int(en[k]))
        z[2] = max(z[2], W[int(en[k])][0])
    stats = dict(n_exposures=len(ue), n_detections=len(Uq), n_near=int(near.sum()), n_dense=len(sD), n_cands=len(out),
                 seasons={str(y): dict(n_exp=a, n_nights=len(b), tol_max=round(c, 2)) for y, (a, b, c) in sorted(sea.items())})
    return out, stats


# ---------------------------------------------------------------- stage B
def _extend(arc, G, sigma):
    return arc.extend([g["mid"] for g in G], [g["ra"] for g in G], [g["dec"] for g in G], sigma=sigma, site=[g["site"] for g in G])


def refit(arc, G, p0, rules=RULES):
    """6-parameter fit of the arc plus points G from p0 -> (ok, p6, x0, v0, rms, residuals of G ["])."""
    a = _extend(arc, G, rules["sig_cat"])
    q, _ = a.fit6(p0)
    x, v = a.from_p6(q)
    r2 = a.residuals(x, v) * np.r_[a.sigma, a.sigma]
    n = len(a)
    res = np.hypot(r2[:n], r2[n:])[len(arc):]
    rms = float(np.sqrt(np.mean(r2 ** 2)))
    return bool(orbit.is_bound(x, v) and rms <= rules["rms_max"] and res.max() <= rules["res_max"]), q, x, v, rms, res


def _pool(pool):
    """(jd, observer positions, ra, dec, exposure index) arrays of candidates (any sites)."""
    mid, site = np.array([c["mid"] for c in pool]), np.array([c["site"] for c in pool], object)
    jd, ob = np.zeros(len(pool)), np.zeros((len(pool), 3))
    for s in set(site.tolist()):
        m = site == s
        jd[m], ob[m] = orbit.observer(mid[m], s)
    return jd, ob, np.array([c["ra"] for c in pool]), np.array([c["dec"] for c in pool]), np.array([c["e"] for c in pool])


def grow(arc, orb, G, q, x, v, pool, ob, rules=RULES):
    """Add pool members within ``link``" of the current prediction, nearest first, one per exposure, refit after each."""
    jd, obs, ra, de, ee = ob
    used, tried = {g["e"] for g in G}, np.zeros(len(pool), bool)
    while True:
        pr, pd = orbit.radec(x, v, orb.t0, jd, obs)
        d = _sep(ra, de, pr[0], pd[0])
        d[np.isin(ee, list(used)) | tried] = np.inf
        i = int(np.argmin(d)) if len(d) else 0
        if not len(d) or d[i] >= rules["link"]:
            return G, q, x, v
        tried[i] = True
        r = refit(arc, G + [pool[i]], q, rules)
        if r[0]:
            G, (q, x, v) = G + [pool[i]], r[1:4]
            used.add(pool[i]["e"])


def verdict(G, arc_nights):
    """(hit, new nights, {season: nights}) by the pre-registered rule; season 0 (the arc's own) does not count."""
    nn = sorted({c["night"] for c in G} - set(arc_nights))
    ss = {}
    for c in G:
        if c["night"] in nn and c["season"] != 0:
            ss.setdefault(c["season"], set()).add(c["night"])
    ns = {y: len(v) for y, v in sorted(ss.items())}
    return bool(max(ns.values(), default=0) >= 2 or sum(ns.values()) >= 3), nn, ns


def strong(ns, dm, rules=RULES):
    """The strong tier: >= 3 new-season nights over >= 2 seasons, or >= 4; magnitude offsets within dmag_spread."""
    n = sum(ns.values())
    return bool(((n >= 3 and len(ns) >= 2) or n >= 4) and (np.ptp(dm) if dm else 0.0) <= rules["dmag_spread"])


def stage_b(arc, orb, L, C, rules=RULES):
    """Groups, seeded refits, growth, iteration over all candidates -> results (strong first) and group counts."""
    S, sn = L.states()
    an = sorted(set(night(arc.mjd).tolist()))
    C = [dict(c, i=i) for i, c in enumerate(c for c in C if c["night"] not in an)]
    groups, cur, hi = [], [], -np.inf
    for c in sorted(C, key=lambda c: c["s"]):
        if cur and c["s"] - c["sw"] > hi:
            groups.append(cur)
            cur, hi = [], -np.inf
        cur.append(c)
        hi = max(hi, c["s"] + c["sw"])
    if cur:
        groups.append(cur)
    multi = [g for g in groups if len({c["night"] for c in g}) >= 2]
    res, seen = [], set()
    for g in multi:
        gob = _pool(g)
        for c in sorted(g, key=lambda c: c["across"]):              # every member is a seed
            st = np.array([np.interp(c["s"], sn, S[:, j]) for j in range(6)])
            r = refit(arc, [c], arc.to_p6(st[:3], st[3:]), rules)
            if not r[0]:
                continue
            G, q, x, v = grow(arc, orb, [c], *r[1:4], g, gob, rules)
            key = frozenset(m["i"] for m in G)
            if len({m["night"] for m in G}) < 2 or key in seen:
                continue
            seen.add(key)
            hit, nn, ns = verdict(G, an)
            res.append(dict(hit=hit, q=q, x=x, v=v, members=[m["i"] for m in G]))
    cob = _pool(C) if C else None
    for r in res:
        G = [C[i] for i in r["members"]]
        if r["hit"]:                                                # iteration: grow over ALL candidates
            G, r["q"], r["x"], r["v"] = grow(arc, orb, G, r["q"], r["x"], r["v"], C, cob, rules)
        ok, q, x, v, rms, rr = refit(arc, G, r["q"], rules)
        hit, nn, ns = verdict(G, an)
        dm = [c["dm"] for c in G if c["dm"] is not None]
        r.update(hit=bool(hit and ok), n=len(G), new_nights=len(nn), nights=nn, new_season_nights={str(k): n for k, n in ns.items()},
                 members=[c["i"] for c in G], rms=rms, res=rr.round(3).tolist(), elements=orbit.elements(x, v), x=x, v=v,
                 points=[{k: c[k] for k in ("source", "exposure", "mid", "site", "ra", "dec", "mag", "band", "dm", "s", "across", "night", "season")}
                         for c in G])
        r["strong"] = bool(r["hit"] and strong(ns, dm, rules))
        r.pop("q")
    res.sort(key=lambda r: (-r["strong"], -r["hit"], -r["new_nights"], -r["n"]))
    out, sk = [], set()
    for r in res:
        k = frozenset(r["members"])
        if k not in sk:
            sk.add(k)
            out.append(r)
    return out, dict(n_groups=len(groups), n_multi=len(multi))


def search(arc, sources, start, end, mags=None, H=None, site="W84", r_min=5.0, r_max=200.0, cache=None, rules=RULES, log=print,
           start_state=None):
    """The LOV search of one arc (orbit.Arc) in ``sources`` ({name: source}) between two UTC MJDs. mags: the arc's
    (mag, band) rows for the magnitude window, or H: r-band absolute magnitude (neither: no magnitude cut); start_state:
    (x0, v0) at arc.t0 to start a local fit from instead of ``orbit.fit``'s grid (controls: the rotated best fit).
    -> dict(status, lov, H, stage_a, n_groups, n_multi, n_hits, n_strong, results)."""
    orb = _local(arc, *start_state) if start_state else orbit.fit(arc, r_min, r_max)
    if orb is None:
        return dict(status="no_orbit", n_hits=0, n_strong=0, results=[])
    L = LOV(arc, orb, rules["dchi"])
    H = abs_mag(arc, orb, mags) if H is None else H
    log(f"  LOV: {len(L.nodes)} nodes, a {L.summary()['a_range'][0]:.0f}-{L.summary()['a_range'][1]:.0f} AU")
    C, st = stage_a(arc, orb, L, detections(L, sources, start, end, site, cache, log), H, rules, log)
    R, g = stage_b(arc, orb, L, C, rules)
    log(f"  stage B: {len(C)} candidates, {g['n_multi']} multi-night groups, {sum(r['hit'] for r in R)} hits, "
        f"{sum(r['strong'] for r in R)} strong")
    return dict(status="searched", orbit=orb, lov=L.summary(), H=H, stage_a=st, **g, n_hits=sum(r["hit"] for r in R),
                n_strong=sum(r["strong"] for r in R), results=R[:30])


def run(arc, sources, start, end, mags=None, H=None, controls=tuple(CONTROLS), site="W84", r_min=5.0, r_max=200.0, rules=RULES,
        log=print):
    """``search`` on the arc and on its controls (CONTROLS: rotations about the ecliptic pole), sharing one tile cache;
    then leave-one-season-out on the arc plus the best strong hit. -> dict(real, controls {k: search}, clean, loso)."""
    cache = {}
    log("real arc")
    real = search(arc, sources, start, end, mags, H, site, r_min, r_max, cache, rules, log)
    if real["status"] != "searched":
        return dict(real=real, controls={}, clean=None)
    H = real["H"] if H is None else H
    o = real["orbit"]
    ctl = {}
    for k in controls:
        log(f"control k{k} ({CONTROLS[k]:+g} deg)")
        R = _rotz(CONTROLS[k])
        ctl[k] = search(control_arc(arc, CONTROLS[k], o), sources, start, end, None, H, site, r_min, r_max, cache, rules, log,
                        (R @ o.x0, R @ o.v0))
    out = dict(real=real, controls=ctl, clean=not any(c.get("n_strong") for c in ctl.values()))
    best = next((r for r in real.get("results", []) if r["strong"]), None)
    if best:
        P = best["points"]
        a2 = arc.extend([p["mid"] for p in P], [p["ra"] for p in P], [p["dec"] for p in P], sigma=rules["sig_cat"], site=[p["site"] for p in P])
        out["loso"] = leave_one_season_out(a2, r_min, r_max, start=_local(a2, best["x"], best["v"]))
    return out


# ---------------------------------------------------------------- checks of a hit
def _pred(orb, mjd, site, n=300, seed=5):
    """Best-fit RA, Dec at UTC MJDs from ``site`` and the 68% radius ["] of n linear-covariance draws."""
    S = np.r_[[orb.state], np.random.default_rng(seed).multivariate_normal(orb.state, orb.cov, n)]
    RA, DE = orbit.predict(S, orb.t0, np.atleast_1d(mjd), site)
    return RA[0], DE[0], np.percentile(_sep(RA[1:], DE[1:], RA[0], DE[0]), 68.3, axis=0)


def leave_one_season_out(arc, r_min=5.0, r_max=200.0, gap=120.0, n=300, start=None):
    """Each season (``seasons``: split at gaps > ``gap`` days) left out once: the orbit of the others (a local fit from
    the orbit of all rows, ``start`` or ``orbit.fit``) predicts its first and last rows. A season passes when every offset
    is <= max(1", 3 x the 68% radius of the prediction from n covariance draws).
    -> {season: dict(rows, rms, a, offsets, s68, passed)} (passed None: fewer than 4 rows left, or no bound orbit)."""
    lab = seasons(arc.mjd, gap)
    full = start or orbit.fit(arc, r_min, r_max)
    out = {}
    for y in sorted(set(lab.tolist())):
        keep, m = lab != y, np.flatnonzero(lab == y)
        if keep.sum() < 4:
            out[str(y)] = dict(rows=int(len(m)), passed=None, why="fewer than 4 rows left")
            continue
        o = _local(_sub(arc, keep), full.x0, full.v0) if full else None
        if o is None:
            out[str(y)] = dict(rows=int(len(m)), passed=None, why="no orbit without this season")
            continue
        k = m[[int(np.argmin(arc.mjd[m])), int(np.argmax(arc.mjd[m]))]]
        k = np.unique(k)
        off, s68 = [], []
        for j in k:
            ra, de, s = _pred(o, arc.mjd[j], arc.site[j], n)
            off.append(float(_sep(arc.ra[j], arc.dec[j], ra[0], de[0])))
            s68.append(float(s[0]))
        out[str(y)] = dict(rows=int(len(m)), rms=o.rms, a=o.elements()["a"], offsets=off, s68=s68,
                           passed=bool(all(d <= max(1.0, 3 * s) for d, s in zip(off, s68))))
    return out


def verify(arc, points, cutouts, r_min=5.0, r_max=200.0, rules=IMAGE, state=None):
    """Measure each hit point on its own image. Per point (dict with mid, ra, dec, site and night, e.g. a hit's
    ``points``): the orbit of the arc plus the other points predicts it (68% radius s68); ``loo_ok`` if the catalogue
    position is within max(1", 3 s68). ``cutouts(point)`` -> paths of cutouts (``archives.write_cut`` format) holding
    it; on the first that covers it a PSF fit (``extend.point``) within R = clip(3 s68, 2", 6") of the prediction:
    ``img_ok`` at S/N >= 5, point-like, not on a Legacy Survey source and within 1" of the catalogue position; the same
    fit at 24 control offsets (60-120") gives the control pass rate. Verified = loo_ok and img_ok; the arc is refitted
    with the verified image positions. ``confirmed``: verified points on >= 2 nights of one season other than the arc's,
    refit bound with rms <= 0.2". The orbits are local fits from ``state`` (x0, v0 at arc.t0: the hit's ``x``, ``v``) or
    from ``orbit.fit`` of the arc plus all points. Point status: ``measured``, ``off_image`` (no cutout holds it) or
    ``failed`` (a download or a frame's calibration query failed: ``error``; unknown, not absent).
    -> dict(points, verified, failed, new_season_nights, orbit, confirmed)."""
    from . import extend, images
    sig = RULES["sig_cat"]
    P = [dict(p) for p in points]
    if state is None:
        full = orbit.fit(_extend(arc, P, sig), r_min, r_max)
        state = (full.x0, full.v0) if full else None
    for j, p in enumerate(P):
        o = _local(_extend(arc, P[:j] + P[j + 1:], sig), *state) if state else None
        if o is None:
            p.update(status="no_loo_orbit", loo_ok=False, img_ok=False)
            continue
        ra, de, s = _pred(o, p["mid"], p["site"])
        ra, de, s68 = float(ra[0]), float(de[0]), float(s[0])
        R = float(np.clip(3 * s68, rules["r_min"], rules["r_max"]))
        p.update(pred_ra=ra, pred_dec=de, s68=s68, R=R, loo_sep=float(_sep(p["ra"], p["dec"], ra, de)))
        p["loo_ok"] = p["loo_sep"] <= max(rules["loo_min"], 3 * s68)
        p.update(status="off_image", img_ok=False)
        ok = lambda m: bool(m and m["snr"] >= rules["snr"] and images.point_like(m["snr"], m["shape"]) and not m["masked"] and m["offset"] <= R)
        try:
            paths = cutouts(p) or []
        except extend.SKIP as e:                     # a failed download is a failure, never "not on the image"
            p.update(status="failed", error=f"cutouts: {type(e).__name__}: {str(e)[:200]}")
            continue
        for path in paths:
            try:
                fr = extend.Frame(path, ra, de)
                x, y = fr.sky2pix(ra, de)
                if not (np.isfinite(x[0]) and 20 < x[0] < fr.r.shape[1] - 20 and 20 < y[0] < fr.r.shape[0] - 20):
                    continue
                m = extend.point(fr, ra, de, R)
                c = np.cos(np.radians(de))
                ctl = [ok(extend.point(fr, ra + dx / 3600 / c, de + dy / 3600, R)) for dx, dy in extend.CONTROLS[:rules["controls"]]]
            except extend.SKIP as e:                 # e.g. the Gaia or Legacy Survey query of the calibration
                p.update(status="failed", error=f"{path}: {type(e).__name__}: {str(e)[:200]}")
                continue
            p.update(status="measured", path=str(path), meas=m, ctl_n=len(ctl), ctl_pass=int(sum(ctl)),
                     img_ok=ok(m) and float(_sep(m["ra"], m["dec"], p["ra"], p["dec"])) <= rules["cat_sep"])
            p.pop("error", None)
            break
    V = [p for p in P if p["loo_ok"] and p["img_ok"]]
    o = None
    if V:
        a2 = arc.extend([p["mid"] for p in V], [p["meas"]["ra"] for p in V], [p["meas"]["dec"] for p in V],
                        sigma=[max(p["meas"]["sig"], 0.05) for p in V], site=[p["site"] for p in V])
        o = _local(a2, *state)
    tmid = 0.5 * (arc.mjd.min() + arc.mjd.max())
    per = {}
    for p in V:
        y = int(season(p["mid"], tmid))
        if y != 0 and int(night(p["mid"])) not in set(night(arc.mjd).tolist()):
            per.setdefault(y, set()).add(int(night(p["mid"])))
    return dict(points=P, verified=len(V), failed=sum(p["status"] == "failed" for p in P), new_season_nights={str(k): len(v) for k, v in sorted(per.items())},
                orbit=o, confirmed=bool(o is not None and o.bound and o.rms <= RULES["rms_max"] and max(map(len, per.values()), default=0) >= 2))
