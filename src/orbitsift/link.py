"""Link single-night detections of a slow distant mover across nights, with exact parallax.

Model (Bernstein & Khushalani 2000, AJ 120, 3323): tangent-plane frame (e1 east, e2 north, e3 = line of
sight to the field centre); the object is at barycentric X = (alpha + adot t, beta + bdot t, 1) / gamma,
gamma = 1 / distance, plus a small radial velocity gdot and the Sun's pull as a uniform shrink of the
position (c = GM gamma^3 t^2 / 2):

    theta_x = (alpha (1 - c) + adot t - gamma x_E) / (1 + gdot t - c - gamma z_E)      (same for y)

with (x_E, y_E, z_E) the observer in that frame. For fixed gamma, u = theta + gamma (E_xy - theta E_z)
moves on a straight line, so linking is a search for straight lines in u across >= 3 nights. A
triple's gamma is solved in closed form (u is linear in gamma), so the gamma grid only sets the seed
tolerance, not the precision.
"""
import numpy as np
from scipy.spatial import cKDTree

from . import _native
from .orbit import GM_SUN, centre_ra, observer, unit

AS = np.pi / 180 / 3600              # one arcsec in radians


def frame(ra0, dec0):
    """Rows e1 (east), e2 (north), e3 (line of sight) of the tangent frame at (ra0, dec0), in ICRS."""
    a, d = np.radians(ra0), np.radians(dec0)
    return np.array([[-np.sin(a), np.cos(a), 0],
                     [-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)],
                     [np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]])


def to_plane(ra, dec, mjd, ra0, dec0, site="W84"):
    """Gnomonic coordinates theta (n, 2) [rad] and observer position in the frame (n, 3) [AU]. site: an MPC code, or a
    function mjd (UTC) -> barycentric ICRS observer positions (n, 3) [AU], or one MPC code per row."""
    R = frame(ra0, dec0)
    v = unit(ra, dec) @ R.T
    if callable(site):
        E = site(mjd)
    elif np.ndim(site):                              # one MPC code per row (NSC: W84, 695, V00)
        site, mjd = np.asarray(site), np.atleast_1d(np.asarray(mjd, float))
        E = np.empty((len(mjd), 3))
        for s in np.unique(site):
            m = site == s
            E[m] = observer(mjd[m], str(s))[1]
    else:
        E = observer(mjd, site)[1]
    return v[:, :2] / v[:, 2:], E @ R.T


def from_plane(theta, ra0, dec0):
    """Inverse of the gnomonic projection -> RA, Dec [deg]."""
    v = np.c_[theta, np.ones(len(theta))] @ frame(ra0, dec0)
    v /= np.linalg.norm(v, axis=1)[:, None]
    return np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360, np.degrees(np.arcsin(v[:, 2]))


def predict(p, t, E):
    """theta (n, 2) for p = (alpha, beta, adot, bdot, gamma[, gdot]) [rad, rad/day, 1/AU, 1/day] at
    times t [days from the frame epoch] seen from E (n, 3)."""
    a, b, ad, bd, g = p[:5]
    gd = p[5] if len(p) > 5 else 0.0
    c = 0.5 * GM_SUN * g ** 3 * t ** 2
    den = 1 + gd * t - c - g * E[:, 2]
    out = np.empty((len(den), 2))                     # (np.c_ costs more than the arithmetic)
    out[:, 0] = (a * (1 - c) + ad * t - g * E[:, 0]) / den
    out[:, 1] = (b * (1 - c) + bd * t - g * E[:, 1]) / den
    return out


def jacobian(p, t, E):
    J = np.empty((2 * len(t), len(p)))
    for k in range(len(p)):
        dp = np.zeros(len(p))
        dp[k] = (1e-9, 1e-9, 1e-12, 1e-12, 1e-8, 1e-12)[k]
        J[:, k] = ((predict(p + dp, t, E) - predict(p - dp, t, E)) / (2 * dp[k])).ravel()
    return J


def fit(theta, t, E, g0, sig_g=None, sig=0.2, iters=8):
    """Gauss-Newton on (alpha, beta, adot, bdot, gamma, gdot) with priors gamma ~ N(g0, sig_g) (none if
    sig_g is None) and gdot ~ N(0, gamma x escape speed / 2). sig: astrometric sigma [arcsec].
    Returns p, rms [arcsec], H^-1 (multiply by (sig AS)^2 for the covariance)."""
    u = theta * (1 - g0 * E[:, 2:]) + g0 * E[:, :2]
    A = np.c_[np.ones_like(t), t]
    ca, cb = np.linalg.lstsq(A, u, rcond=None)[0].T
    p = np.array([ca[0], cb[0], ca[1], cb[1], g0, 0.0])
    s = sig * AS
    pg = 0.0 if sig_g is None else s / sig_g
    pd = s / (g0 * np.sqrt(2 * GM_SUN * g0) / 2)
    P = np.zeros((2, 6))
    P[0, 4], P[1, 5] = pg, pd
    for _ in range(iters):
        r = np.r_[(theta - predict(p, t, E)).ravel(), pg * (g0 - p[4]), -pd * p[5]]
        J = np.r_[jacobian(p, t, E), P]
        p = p + np.linalg.lstsq(J, r, rcond=None)[0]
    res = theta - predict(p, t, E)
    J = np.r_[jacobian(p, t, E), P]
    return p, float(np.sqrt((res ** 2).sum(1).mean()) / AS), np.linalg.pinv(J.T @ J)


# Stacked fits: ``fit`` for many detection sets at once, bit for bit the same p and rms (same element-wise
# operations in the same order, one LAPACK dgelsd per set through the gufunc behind np.linalg.lstsq).
_DP = np.array([1e-9, 1e-9, 1e-12, 1e-12, 1e-8, 1e-12])
_DPM = np.diag(_DP)
_G3I, _G3M = [0, 5, 11], [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0]   # rows (of 13) with gamma, gamma + dg, gamma - dg
try:
    _LSQ = np.linalg._umath_linalg.lstsq
except AttributeError:                                              # pragma: no cover (private numpy API)
    _LSQ = None


_PAIRCHUNK = 1e7      # link(): expected night-pair matches per block (one 82 MB catalogue tile asked for > 30 GB in one)


def _lstsq(A, b):
    """np.linalg.lstsq(A[i], b[i], rcond=None)[0] for every i of a stack."""
    if _LSQ is None:                                                 # pragma: no cover
        return np.array([np.linalg.lstsq(a, y, rcond=None)[0] for a, y in zip(A, b)])
    with np.errstate(over="ignore", divide="ignore", under="ignore", invalid="ignore"):
        return _LSQ(A, b, np.finfo(float).eps * max(A.shape[-2:]), signature="ddd->ddid")[0]


def _cube(g):
    """g ** 3 element by element as numpy scalars (as ``predict`` computes it for one p)."""
    return np.array([x ** 3 for x in g.ravel()]).reshape(g.shape)


def _predict13(p, t, E):
    """``predict`` at p (k, 6) and at the 12 central-difference points of ``jacobian`` -> (k, 13, n, 2)."""
    P = np.concatenate([p[:, None], p[:, None] + _DPM, p[:, None] - _DPM], 1)          # (k, 13, 6)
    G3 = _cube(P[:, _G3I, 4])[:, _G3M]
    P = P[..., None]
    t, E = t[:, None], E[:, None]
    c = (0.5 * GM_SUN * G3)[..., None] * t ** 2
    g, omc = P[:, :, 4], 1 - c
    den = 1 + P[:, :, 5] * t - c - g * E[..., 2]
    out = np.empty(den.shape + (2,))
    out[..., 0] = (P[:, :, 0] * omc + P[:, :, 2] * t - g * E[..., 0]) / den
    out[..., 1] = (P[:, :, 1] * omc + P[:, :, 3] * t - g * E[..., 1]) / den
    return out


def _predict1(p, t, E):
    """``predict`` for k parameter sets at once -> (k, n, 2)."""
    a, b, ad, bd, g, gd = (p[:, k:k + 1] for k in range(6))
    c = (0.5 * GM_SUN * _cube(p[:, 4]))[:, None] * t ** 2
    den = 1 + gd * t - c - g * E[..., 2]
    return np.stack([(a * (1 - c) + ad * t - g * E[..., 0]) / den, (b * (1 - c) + bd * t - g * E[..., 1]) / den], -1)


def fit_many(theta, t, E, g0, sig_g=None, sig=0.2, iters=8):
    """``fit`` for k sets of n detections at once: theta (k, n, 2), t (k, n), E (k, n, 3) -> p (k, 6),
    rms (k,) ["], identical to fitting each set alone (H^-1 is not computed)."""
    k, n = t.shape
    u = theta * (1 - g0 * E[..., 2:]) + g0 * E[..., :2]
    x = _lstsq(np.stack([np.ones_like(t), t], -1), u)
    p = np.stack([x[:, 0, 0], x[:, 0, 1], x[:, 1, 0], x[:, 1, 1], np.full(k, g0), np.zeros(k)], 1)
    s = sig * AS
    pg = 0.0 if sig_g is None else s / sig_g
    pd = s / (g0 * np.sqrt(2 * GM_SUN * g0) / 2)
    J = np.zeros((k, 2 * n + 2, 6))
    J[:, 2 * n, 4], J[:, 2 * n + 1, 5] = pg, pd
    r = np.empty((k, 2 * n + 2, 1))
    for _ in range(iters):
        pr = _predict13(p, t, E)
        r[:, :2 * n, 0] = (theta - pr[:, 0]).reshape(k, 2 * n)
        r[:, 2 * n, 0], r[:, 2 * n + 1, 0] = pg * (g0 - p[:, 4]), -pd * p[:, 5]
        J[:, :2 * n] = ((pr[:, 1:7] - pr[:, 7:13]) / (2 * _DP)[None, :, None, None]).reshape(k, 6, 2 * n).transpose(0, 2, 1)
        p = p + _lstsq(J, r)[..., 0]
    res = theta - _predict1(p, t, E)
    return p, np.sqrt((res ** 2).sum(2).mean(1)) / AS


def _occupancy(pts, cell):
    """Grid of ``cell``-sized squares (origin = min of pts) marking every square next to (3 x 3) one holding a
    point: anything within ``cell`` of a point lies in a marked square."""
    if not len(pts):
        return None
    o = pts.min(0)
    ij = ((pts - o) / cell).astype(int) + 1
    G = np.zeros(tuple(ij.max(0) + 2), bool)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            G[ij[:, 0] + a, ij[:, 1] + b] = True
    return o, G


def _maybe_near(grid, Q, cell):
    """False where no point of ``_occupancy`` can lie within ``cell`` of Q (a cheap exact pre-filter)."""
    if grid is None:
        return np.zeros(len(Q), bool)
    o, G = grid
    ij = np.floor((Q - o) / cell) + 1
    ok = (ij >= 0).all(1) & (ij[:, 0] < G.shape[0]) & (ij[:, 1] < G.shape[1])
    out = np.zeros(len(Q), bool)
    out[ok] = G[ij[ok, 0].astype(int), ij[ok, 1].astype(int)]
    return out


def link(theta, t, night, E, gmin=1 / 150, gmax=1 / 30, sig=0.2, dgam=2e-4, nmin=4, rms_max=None, mag=None,
         dmag=1.0, dtmax=40.0, rcap=600.0, gate=None, vfac=1.0, curvature=False, amask=None, ext_days=None):
    """All sets of detections on >= nmin distinct nights that fit one bound orbit at 1/gamma in [1/gmax, 1/gmin].

    theta, t (days from the frame epoch), night (int), E: from to_plane. sig: astrometric sigma [arcsec].
    Seeds are night pairs (A, B), B - A <= dtmax days (None: no limit), with >= 1 night between them;
    in-between detections near the interpolated u-line are checked exactly (closed-form gamma).
    Seed sets of >= 3 nights (>= nmin without dtmax) get a 6-parameter fit and are then extended night
    by night along the fitted orbit: the 10 detections nearest to the prediction (within rcap ") are
    tried in order and the first that keeps rms <= rms_max is added.
    mag (optional): magnitudes; detections in a set must agree within dmag.
    gate (optional, e.g. 4): extension candidates farther from the prediction at their own epoch than
    gate * sqrt((rms_max / sig)^2 (n + 1) + 12) * sig * sqrt(1 + lambda_max(J H J^T)) (H: the set's fit covariance
    / sig^2 with the priors, n: set size) are not fitted. The linearised refit could not bring them under
    rms_max, so the links are the same (gate 3 and 4: identical on the dense test tiles; 2 was not).
    Near mode (8-35 AU, any direction of motion; defaults keep the TNO behaviour):
    vfac: speed bound in units of the escape speed (1.1 admits near-parabolic comets).
    curvature: seed tolerance from the Earth's real deviation from a straight line over dtmax (GM dtmax^2 / 8, x1.5,
    + 0.002 AU) instead of a fixed 2 AU, and the pair radius grows by the u-plane offset a gamma mismatch adds between
    the two nights; this allows dgam ~ 2e-3 at 8-35 AU with a tolerance of ~8" instead of 42".
    amask (bool per detection): only these start a seed pair (the core of a region; the margin supplies later nights).
    ext_days: extend only to nights within this many days of the seed's mean epoch (the motion model is not meant
    for multi-season arcs at 8-14 AU).
    Returns [(sorted detection indices, p, rms ["])], longest first, no two sharing >= 2 detections."""
    rms_max = rms_max or 2.5 * sig
    nseed = 3 if dtmax else nmin
    nights = np.unique(night)
    by = {n: np.flatnonzero(night == n) for n in nights}
    byA = by if amask is None else {n: v[np.asarray(amask)[v]] for n, v in by.items()}
    tn = {n: t[by[n]].mean() for n in nights}
    En = {n: E[by[n]].mean(0) for n in nights}
    ttree = {n: cKDTree(theta[by[n]]) for n in nights}
    w = E[:, :2] - theta * E[:, 2:]                     # u = theta + gamma * w   (exact)
    dev = 1.5 * GM_SUN * dtmax ** 2 / 8 + 0.002 if curvature else 2.0     # AU: the observer's deviation from a line
    tol = 4 * sig * AS + dgam / 2 * dev                 # seed tolerance: astrometry + gamma grid mismatch
    cell = tol * 1.001
    gsig = (gmax - gmin) / 2

    def ok_g(g):
        return gmin * 0.9 <= g <= gmax * 1.1

    def fitsets(sets, g):
        """``fit`` of many index lists (any sizes) -> [(p, rms)] in input order, stacked by size."""
        out = [None] * len(sets)
        bylen = {}
        for q, ss in enumerate(sets):
            bylen.setdefault(len(ss), []).append(q)
        for qs in bylen.values():
            ix = np.array([sets[q] for q in qs])
            p, rms = fit_many(theta[ix], t[ix], E[ix], g, gsig, sig)
            for z, q in enumerate(qs):
                out[q] = (p[z], float(rms[z]))
        return out

    def radii(todo, ss, p, g0):
        """Gate radius [rad] per night of todo for the set ss at p (fit prior centre g0): one finite-difference
        evaluation (jacobian's steps) at the set's epochs and the nights' mean epochs."""
        sl = sorted(ss)
        m = len(sl)
        tt = np.r_[t[sl], [tn[n] for n in todo]]
        EE = np.r_[E[sl], E[[by[n][0] for n in todo]]]
        pr = _predict13(np.asarray(p, float)[None], tt[None], EE[None])[0]
        J = ((pr[1:7] - pr[7:13]) / (2 * _DP)[:, None, None]).transpose(1, 2, 0)        # (epochs, 2, 6)
        s_ = sig * AS
        Js = J[:m].reshape(2 * m, 6)
        A = Js.T @ Js
        A[4, 4] += (s_ / gsig) ** 2
        A[5, 5] += (s_ / (g0 * np.sqrt(2 * GM_SUN * g0) / 2)) ** 2
        try:
            H = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            H = np.linalg.pinv(A)
        M = np.eye(2) + J[m:] @ H @ J[m:].transpose(0, 2, 1)       # prediction + measurement covariance / sig^2
        K2 = gate ** 2 * ((rms_max / sig) ** 2 * (len(ss) + 1) + 12) * s_ ** 2
        return np.sqrt(K2 * np.linalg.eigvalsh(M).max(1))

    def pycands(n, q, med):
        """The 10 detections of night n nearest to q within rcap (|mag - med| < dmag), nearest first."""
        ix = by[n]
        # ponytail: fixed radius, the refit decides; the validated runs used this (a
        # covariance-based radius was always above the cap)
        c = ix[ttree[n].query_ball_point(q, rcap * AS)]
        if mag is not None:
            c = c[np.abs(mag[c] - med) < dmag]
        return c[np.argsort(np.linalg.norm(theta[c] - q, axis=1))][:10]

    def extend(ss, p, g0):
        """Night by night (nearest in time first), add the first of the 10 detections nearest to the
        prediction (within rcap) that keeps the fit good. Candidates are fitted in stacks of ``budget``
        tries across nights, cut at the first acceptance (the orbit, and so later predictions, change
        there); the result is the same as trying them one at a time."""
        ss = set(ss)
        have = set(night[list(ss)])
        tc = t[list(ss)].mean()
        todo = sorted((n for n in nights if n not in have and (ext_days is None or abs(tn[n] - tc) <= ext_days)),
                      key=lambda n: abs(tn[n] - tc))
        # ponytail: budget 40 first (most seeds are chance: nothing accepted), 1 after an acceptance (real
        # movers accept night after night), x4 after a stack with none; tuned on dense survey tiles, not per tile
        cands, pos, off, budget = {}, 0, 0, 40
        R = med = None                                # per (ss, p): gate radii, median magnitude
        while pos < len(todo):
            tries, z, o = [], pos, off
            while z < len(todo) and len(tries) < budget:
                if z not in cands:
                    zz = range(z, min(z + max(1, budget // 4), len(todo)))
                    pr = predict(p, np.array([tn[todo[y]] for y in zz]), E[[by[todo[y]][0] for y in zz]])
                    if med is None and mag is not None:
                        med = np.median(mag[list(ss)])
                    if grid is not None:                    # native search; -1: a query left to numpy (ties, edge of rcap)
                        flat, cnt = grid.cands(pr, np.array([npos[todo[y]] for y in zz], np.int64),
                                               None if mag is None else float(med), dmag, 10)
                        o_ = 0
                        for y, q, c_ in zip(zz, pr, cnt):
                            if c_ >= 0:
                                cands[y] = flat[o_:o_ + c_]
                                o_ += c_
                            else:
                                cands[y] = pycands(todo[y], q, med)
                    else:
                        for y, q in zip(zz, pr):
                            cands[y] = pycands(todo[y], q, med)
                    if gate is not None:
                        if R is None:
                            R = radii(todo, ss, p, g0)
                        gy = [y for y in zz if R[y] < rcap * AS and len(cands[y])]
                        if gy:
                            cat = np.concatenate([cands[y] for y in gy])
                            d2 = ((theta[cat] - predict(p, t[cat], E[cat])) ** 2).sum(1)
                            o_ = 0
                            for y in gy:
                                n_ = len(cands[y])
                                cands[y] = cands[y][d2[o_:o_ + n_] <= R[y] ** 2]
                                o_ += n_
                c = cands[z][o:o + budget - len(tries)]
                tries += [(z, k) for k in c]
                z, o = (z + 1, 0) if o + len(c) >= len(cands[z]) else (z, o + len(c))
            if not tries:
                break
            for (zh, k), (p2, rms2) in zip(tries, fitsets([list(ss | {k}) for _, k in tries], p[4])):
                if rms2 <= rms_max and ok_g(p2[4]):
                    ss.add(k)
                    g0, p = p[4], p2
                    cands, pos, off, budget = {}, zh + 1, 0, 1
                    R = med = None
                    break
            else:
                pos, off, budget = z, o, budget * 4
        return tuple(sorted(ss)), p

    def pairs(A, B, r, u):
        """Detection pairs (i of night A, j of night B) within r of each other in u, mag-consistent: one block in the
        kd-tree's own order or, when the expected count exceeds _PAIRCHUNK, blocks of A's detections (the same pairs
        in another order, same links; memory stays bounded on dense tiles)."""
        iA = byA[A]
        nA = len(iA)
        if not nA:
            return
        k = 1 + int(4 * nA * len(by[B]) * min(1.0, np.pi * r * r / area) / _PAIRCHUNK)
        for blk in [None] if k == 1 else np.array_split(np.arange(nA), k):
            tA = (trees[A] if amask is None else cKDTree(u[iA])) if blk is None else cKDTree(u[iA[blk]])
            pr = trees[B].sparse_distance_matrix(tA, r, output_type="ndarray")
            if not len(pr):
                continue
            j, i = by[B][pr["i"]], iA[pr["j"] if blk is None else blk[pr["j"]]]
            del pr
            if mag is not None:
                keep = np.abs(mag[i] - mag[j]) < dmag
                i, j = i[keep], j[keep]
            yield i, j

    nat = _native.lib
    theta, w, t = (np.ascontiguousarray(x, float) for x in (theta, w, t))
    mag = None if mag is None else np.ascontiguousarray(mag, float)
    grid = nat.NightGrid(theta, mag, [by[n].astype(np.int64) for n in nights], rcap * AS) if hasattr(nat, "NightGrid") else None
    npos = {n: z for z, n in enumerate(nights)}
    found, tried = {}, set()
    bits = (len(theta) + 1).bit_length()
    area = float(np.prod(np.ptp(theta, axis=0))) or 1.0       # tangent-plane area [rad^2], for pairs()
    for g in np.arange(gmin + dgam / 2, gmax + dgam / 2, dgam):
        u = theta + g * w
        trees = {n: cKDTree(u[by[n]]) for n in nights}
        grids = {}
        gh = min(g + dgam / 2, gmax)
        vmax = vfac * gh * np.sqrt(2 * GM_SUN * gh)     # vfac x escape speed / distance [rad/day]
        for ia, A in enumerate(nights):
            for B in nights[ia + nseed - 1:]:
                if dtmax and tn[B] - tn[A] > dtmax:
                    break
                mids = [C for C in nights if A < C < B]
                r = vmax * (tn[B] - tn[A]) + 2 * tol + (dgam / 2 * 1.1 * np.linalg.norm(En[B] - En[A]) if curvature else 0.0)
                for i, j in pairs(A, B, r, u):
                    exact = nat is not None
                    if exact:                                   # same hits; near-tol distances go to the kd-tree
                        npass, S, Kk, amb = nat.seed_hits(theta, w, u, t, mag, i, j, [(tn[C], by[C]) for C in mids], tol, cell,
                                                          3.5 * sig * AS, gmin * 0.9, gmax * 1.1, dmag)
                        exact = not amb
                    hits = []
                    if not exact:
                        npass = np.zeros(len(i), int)
                    for C in mids if not exact else []:
                        if C not in grids:
                            grids[C] = _occupancy(u[by[C]], cell)
                        f = (tn[C] - t[i]) / (t[j] - t[i])
                        Q = u[i] + f[:, None] * (u[j] - u[i])
                        cnt = np.zeros(len(Q), int)
                        near = np.flatnonzero(_maybe_near(grids[C], Q, cell))            # exact test on these only
                        if len(near):
                            cnt[near] = trees[C].query_ball_point(Q[near], tol, return_length=True)
                        if not cnt.sum():
                            continue
                        s_ = np.repeat(np.arange(len(i)), cnt)
                        k = by[C][np.concatenate(trees[C].query_ball_point(Q[cnt > 0], tol)).astype(int)]
                        fs = f[s_][:, None]
                        R0 = theta[k] - theta[i[s_]] - fs * (theta[j[s_]] - theta[i[s_]])
                        R1 = w[k] - w[i[s_]] - fs * (w[j[s_]] - w[i[s_]])
                        gs = np.clip(-(R0 * R1).sum(1) / np.maximum((R1 ** 2).sum(1), 1e-30), gmin * 0.9, gmax * 1.1)
                        res = np.linalg.norm(R0 + gs[:, None] * R1, axis=1)
                        good = res < 3.5 * sig * AS * np.sqrt(1 + fs[:, 0] ** 2 + (1 - fs[:, 0]) ** 2)
                        if mag is not None:
                            good &= np.abs(mag[k] - mag[i[s_]]) < dmag
                        s_, k = s_[good], k[good]
                        npass += np.bincount(np.unique(s_), minlength=len(i))
                        hits.append((s_, k))
                    cand = np.flatnonzero(npass >= nseed - 2)
                    if not len(cand):
                        continue
                    if not exact:
                        S = np.concatenate([h[0] for h in hits])
                        Kk = np.concatenate([h[1] for h in hits])
                    seeds = []
                    o_ = np.argsort(S, kind="stable")             # hits grouped by pair (Kk[S == q] per q was quadratic)
                    Ss, Ks = S[o_], Kk[o_]
                    lo, hi = np.searchsorted(Ss, cand, "left"), np.searchsorted(Ss, cand, "right")
                    for q, l_, h_ in zip(cand, lo, hi):
                        sset = tuple(sorted({i[q], j[q], *Ks[l_:h_]}))
                        kk = 0                                  # tried holds an exact int key per set, not the tuple:
                        for x in reversed(sset):                # (index + 1) in its own bits-wide field; ~2.6x less memory
                            kk = (kk << bits) | (int(x) + 1)
                        if kk not in tried:
                            tried.add(kk)
                            seeds.append(sset)
                    if not seeds:
                        continue
                    fits = fitsets([list(s) for s in seeds], g)
                    # one wrong hit: refit without the worst point (a seed of nseed points cannot recover)
                    redo = [z for z, (s, (p, rms)) in enumerate(zip(seeds, fits)) if rms > rms_max and len(s) > nseed]
                    drop = []
                    for z in redo:
                        sl = list(seeds[z])
                        r = np.linalg.norm(theta[sl] - predict(fits[z][0], t[sl], E[sl]), axis=1)
                        drop.append(tuple(x for x, rr in zip(sl, r) if rr < r.max()))
                    for z, s, f2 in zip(redo, drop, fitsets([list(s) for s in drop], g)):
                        seeds[z], fits[z] = s, f2
                    for sset, (p, rms) in zip(seeds, fits):
                        if rms > rms_max or len(set(night[list(sset)])) < nseed or not ok_g(p[4]):
                            continue
                        if dtmax:
                            sset, p = extend(sset, p, g)
                            if len(set(night[list(sset)])) < nmin:
                                continue
                            p, rms = fitsets([list(sset)], p[4])[0]
                        found[sset] = (p, rms)
    out, own = [], {}                                 # own: detection -> kept links holding it
    for s_ in sorted(found, key=lambda s_: (-len(s_), found[s_][1])):
        hit = {}
        for x in s_:
            for o in own.get(x, ()):
                hit[o] = hit.get(o, 0) + 1
        if not any(v >= 2 for v in hit.values()):
            for x in s_:
                own.setdefault(x, []).append(len(out))
            out.append((s_, *found[s_]))
    return out


def link_detections(d, ra0, dec0, site="W84", dist_min=30.0, dist_max=150.0, **kw):
    """Run ``link`` on a detection table d (dict of arrays ra, dec, mjd, V, night, id; see
    catalog.detections) in the tangent frame at (ra0, dec0). Returns a list of link dicts:
    n, nights, dist_au, rms, ra, dec (mean), V (median), ids, det = [[ra, dec, mjd, V], ...] (and sites, the MPC
    station of each det row, when d has per-row stations)."""
    if not len(d["ra"]):
        return []
    site = d.get("site", site)                       # per-row stations (catalog.with_sites) win over the single site
    th, E = to_plane(d["ra"], d["dec"], d["mjd"], ra0, dec0, site)
    t = d["mjd"] - d["mjd"].mean()
    res = link(th, t, d["night"], E, gmin=1 / dist_max, gmax=1 / dist_min, mag=d["V"], **kw)
    out = []
    for s_, p, rms in res:
        s_ = list(s_)
        out.append(dict(n=len(s_), nights=int(len(set(d["night"][s_]))), dist_au=float(1 / p[4]), rms=float(rms),
                        ra=centre_ra(d["ra"][s_]), dec=float(np.mean(d["dec"][s_])), V=float(np.nanmedian(d["V"][s_])),
                        ids=[str(x) for x in d["id"][s_]],
                        det=[[float(d["ra"][k]), float(d["dec"][k]), float(d["mjd"][k]), float(d["V"][k])] for k in s_],
                        **({"sites": [str(d["site"][k]) for k in s_]} if "site" in d else {})))
    return out


def synthetic_movers(rng, n, ra0, dec0, mjd, dist=(30, 150), site="W84"):
    """n synthetic movers on random bound orbits near (ra0, dec0) at the given MJDs: returns t, E and a
    list of (p, theta (len(mjd), 2)). Speeds 0.3-1.3 x circular, random direction."""
    t = mjd - mjd.mean()
    _, E = to_plane(np.full(len(mjd), ra0), np.full(len(mjd), dec0), mjd, ra0, dec0, site)
    out = []
    for _ in range(n):
        g = 1 / rng.uniform(*dist)
        v = np.sqrt(GM_SUN * g) * rng.uniform(0.3, 1.3) * g
        ph = rng.uniform(0, 2 * np.pi)
        p = np.array([*rng.uniform(-0.005, 0.005, 2), v * np.cos(ph), v * np.sin(ph), g])
        out.append((p, predict(p, t, E)))
    return t, E, out
