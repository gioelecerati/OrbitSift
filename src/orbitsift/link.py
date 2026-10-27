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

from .orbit import GM_SUN, observer, unit

AS = np.pi / 180 / 3600              # one arcsec in radians


def frame(ra0, dec0):
    """Rows e1 (east), e2 (north), e3 (line of sight) of the tangent frame at (ra0, dec0), in ICRS."""
    a, d = np.radians(ra0), np.radians(dec0)
    return np.array([[-np.sin(a), np.cos(a), 0],
                     [-np.sin(d) * np.cos(a), -np.sin(d) * np.sin(a), np.cos(d)],
                     [np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]])


def to_plane(ra, dec, mjd, ra0, dec0, site="W84"):
    """Gnomonic coordinates theta (n, 2) [rad] and observer position in the frame (n, 3) [AU]."""
    R = frame(ra0, dec0)
    v = unit(ra, dec) @ R.T
    return v[:, :2] / v[:, 2:], observer(mjd, site)[1] @ R.T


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
    return np.c_[(a * (1 - c) + ad * t - g * E[:, 0]) / den, (b * (1 - c) + bd * t - g * E[:, 1]) / den]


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


def link(theta, t, night, E, gmin=1 / 150, gmax=1 / 30, sig=0.2, dgam=2e-4, nmin=4, rms_max=None, mag=None,
         dmag=1.0, dtmax=40.0, rcap=600.0):
    """All sets of detections on >= nmin distinct nights that fit one bound orbit at 1/gamma in [1/gmax, 1/gmin].

    theta, t (days from the frame epoch), night (int), E: from to_plane. sig: astrometric sigma [arcsec].
    Seeds are night pairs (A, B), B - A <= dtmax days (None: no limit), with >= 1 night between them;
    in-between detections near the interpolated u-line are checked exactly (closed-form gamma).
    Seed sets of >= 3 nights (>= nmin without dtmax) get a 6-parameter fit and are then extended night
    by night along the fitted orbit: the 10 detections nearest to the prediction (within rcap ") are
    tried in order and the first that keeps rms <= rms_max is added.
    mag (optional): magnitudes; detections in a set must agree within dmag.
    Returns [(sorted detection indices, p, rms ["])], longest first, no two sharing >= 2 detections."""
    rms_max = rms_max or 2.5 * sig
    nseed = 3 if dtmax else nmin
    nights = np.unique(night)
    by = {n: np.flatnonzero(night == n) for n in nights}
    tn = {n: t[by[n]].mean() for n in nights}
    ttree = {n: cKDTree(theta[by[n]]) for n in nights}
    w = E[:, :2] - theta * E[:, 2:]                     # u = theta + gamma * w   (exact)
    tol = 4 * sig * AS + dgam / 2 * 2.0                 # seed tolerance: astrometry + gamma grid mismatch (|dE| <= 2 AU)
    gsig = (gmax - gmin) / 2

    def ok_g(g):
        return gmin * 0.9 <= g <= gmax * 1.1

    def fitset(ss, g):
        ss = list(ss)
        return fit(theta[ss], t[ss], E[ss], g, gsig, sig)

    def extend(ss, p):
        ss = set(ss)
        have = set(night[list(ss)])
        tc = t[list(ss)].mean()
        for n in sorted((n for n in nights if n not in have), key=lambda n: abs(tn[n] - tc)):
            ix = by[n]
            pr = predict(p, np.array([tn[n]]), E[ix[:1]])[0]
            # ponytail: fixed radius, the refit decides; the validated runs used this (a covariance-based
            # radius was always above the cap)
            cand = ix[ttree[n].query_ball_point(pr, rcap * AS)]
            if mag is not None:
                cand = cand[np.abs(mag[cand] - np.median(mag[list(ss)])) < dmag]
            for k in cand[np.argsort(np.linalg.norm(theta[cand] - pr, axis=1))][:10]:
                p2, rms2, _ = fitset(ss | {k}, p[4])
                if rms2 <= rms_max and ok_g(p2[4]):
                    ss.add(k)
                    p = p2
                    break
        return tuple(sorted(ss)), p

    found, tried = {}, set()
    for g in np.arange(gmin + dgam / 2, gmax + dgam / 2, dgam):
        u = theta + g * w
        trees = {n: cKDTree(u[by[n]]) for n in nights}
        gh = min(g + dgam / 2, gmax)
        vmax = gh * np.sqrt(2 * GM_SUN * gh)            # escape speed / distance [rad/day]
        for ia, A in enumerate(nights):
            for B in nights[ia + nseed - 1:]:
                if dtmax and tn[B] - tn[A] > dtmax:
                    break
                mids = [C for C in nights if A < C < B]
                pr = trees[B].sparse_distance_matrix(trees[A], vmax * (tn[B] - tn[A]) + 2 * tol, output_type="ndarray")
                if not len(pr):
                    continue
                j, i = by[B][pr["i"]], by[A][pr["j"]]
                if mag is not None:
                    keep = np.abs(mag[i] - mag[j]) < dmag
                    i, j = i[keep], j[keep]
                npass = np.zeros(len(i), int)
                hits = []
                for C in mids:
                    f = (tn[C] - t[i]) / (t[j] - t[i])
                    lst = trees[C].query_ball_point(u[i] + f[:, None] * (u[j] - u[i]), tol)
                    cnt = np.array([len(x) for x in lst])
                    if not cnt.sum():
                        continue
                    s_ = np.repeat(np.arange(len(i)), cnt)
                    k = by[C][np.concatenate([x for x in lst if x]).astype(int)]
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
                S = np.concatenate([h[0] for h in hits])
                Kk = np.concatenate([h[1] for h in hits])
                for q in cand:
                    sset = tuple(sorted({i[q], j[q], *Kk[S == q]}))
                    if sset in tried:
                        continue
                    tried.add(sset)
                    p, rms, _ = fitset(sset, g)
                    if rms > rms_max:                      # one wrong hit: refit without the worst point
                        sl = list(sset)
                        r = np.linalg.norm(theta[sl] - predict(p, t[sl], E[sl]), axis=1)
                        sset = tuple(x for x, rr in zip(sl, r) if rr < r.max())
                        p, rms, _ = fitset(sset, g)
                    if rms > rms_max or len(set(night[list(sset)])) < nseed or not ok_g(p[4]):
                        continue
                    if dtmax:
                        sset, p = extend(sset, p)
                        if len(set(night[list(sset)])) < nmin:
                            continue
                        p, rms, _ = fitset(sset, p[4])
                    found[sset] = (p, rms)
    out = []
    for s_ in sorted(found, key=lambda s_: (-len(s_), found[s_][1])):
        if not any(len(set(s_) & set(o[0])) >= 2 for o in out):
            out.append((s_, *found[s_]))
    return out


def link_detections(d, ra0, dec0, site="W84", dist_min=30.0, dist_max=150.0, **kw):
    """Run ``link`` on a detection table d (dict of arrays ra, dec, mjd, V, night, id; see
    catalog.detections) in the tangent frame at (ra0, dec0). Returns a list of link dicts:
    n, nights, dist_au, rms, ra, dec (mean), V (median), ids, det = [[ra, dec, mjd, V], ...]."""
    if not len(d["ra"]):
        return []
    th, E = to_plane(d["ra"], d["dec"], d["mjd"], ra0, dec0, site)
    t = d["mjd"] - d["mjd"].mean()
    res = link(th, t, d["night"], E, gmin=1 / dist_max, gmax=1 / dist_min, mag=d["V"], **kw)
    out = []
    for s_, p, rms in res:
        s_ = list(s_)
        out.append(dict(n=len(s_), nights=int(len(set(d["night"][s_]))), dist_au=float(1 / p[4]), rms=float(rms),
                        ra=float(np.mean(d["ra"][s_])), dec=float(np.mean(d["dec"][s_])), V=float(np.nanmedian(d["V"][s_])),
                        ids=[str(x) for x in d["id"][s_]],
                        det=[[float(d["ra"][k]), float(d["dec"][k]), float(d["mjd"][k]), float(d["V"][k])] for k in s_]))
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
