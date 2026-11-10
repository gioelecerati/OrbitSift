"""N-body integration of test particles under the Sun and the four giant planets, and the
Neptune-Trojan (1:1 resonance) libration test.

Planet states at the start epoch come from JPL DE440s through astropy and jplephem (the kernel, ~32 MB, is
downloaded once into the astropy cache). Astropy's offline 'builtin' ephemeris is not used: its velocities are
off by 0.1-0.4%, enough to shift Neptune's osculating a by up to 0.03 AU and halve a Trojan's libration
amplitude. Integration: scipy
DOP853 in the ecliptic J2000 frame centred on the barycentre of the 5 massive bodies (the inner planets'
mass is added to the Sun). Libration angle: lambda_rel = mean longitude of the particle minus Neptune's
(heliocentric osculating elements), sampled every ``dt_out`` years.
"""
import math
import time

import numpy as np
from scipy.integrate import solve_ivp

from .orbit import ECL, GM_SUN

BODIES = ("sun", "jupiter", "saturn", "uranus", "neptune")
GMP = GM_SUN * np.array([1 + 6.0e-6, 1 / 1047.3486, 1 / 3497.898, 1 / 22902.98, 1 / 19412.24])
L4_RANGE = (20.0, 120.0)        # deg: an L4 librator stays inside for the whole run
L5_RANGE = (240.0, 340.0)
ESCAPE_DA = 1.5                 # AU: |a - a_Neptune| above this at any sample = left the 1:1 resonance


def planets(t0, ephemeris="de440s"):
    """Ecliptic barycentric positions and velocities (5, 3) of Sun + giants at t0 (JD TDB)."""
    from astropy.coordinates import get_body_barycentric_posvel, solar_system_ephemeris
    from astropy.time import Time
    X, W = [], []
    for b in BODIES:
        with solar_system_ephemeris.set(ephemeris):
            p, w = get_body_barycentric_posvel(b, Time(t0, format="jd", scale="tdb"))
        X.append(ECL @ p.xyz.to("au").value)
        W.append(ECL @ w.xyz.to("au/d").value)
    X, W = np.array(X), np.array(W)
    X -= (GMP[:, None] * X).sum(0) / GMP.sum()
    W -= (GMP[:, None] * W).sum(0) / GMP.sum()
    return X, W


def _rhs(t, y, n):
    s = y.reshape(2, 5 + n, 3)
    x = s[0]
    d = x[:5][None, :, :] - x[:, None, :]             # (5 + n, 5, 3): massive body j - body i
    r3 = (d * d).sum(2) ** 1.5
    r3[np.arange(5), np.arange(5)] = np.inf
    return np.concatenate([s[1].ravel(), (GMP[None, :, None] * d / r3[:, :, None]).sum(1).ravel()])


def integrate(t0, states, years, dt_out=20.0, rtol=1e-10):
    """Integrate test particles (n, 6) (barycentric ICRS, AU, AU/d, at t0 JD TDB) for ``years``.
    Returns dict(t [yr], x, v: (n_out, 5 + n, 3) ecliptic; rows 0-4 = Sun, Jupiter, Saturn, Uranus, Neptune)."""
    states = np.atleast_2d(states)
    n = len(states)
    Xp, Wp = planets(t0)
    x, v = states[:, :3] @ ECL.T, states[:, 3:] @ ECL.T
    te = t0 + np.arange(0, years * 365.25 + 1e-6, dt_out * 365.25)
    y0 = np.concatenate([np.r_[Xp, x].ravel(), np.r_[Wp, v].ravel()])
    S = solve_ivp(_rhs, (t0, te[-1]), y0, method="DOP853", t_eval=te, rtol=rtol, atol=1e-14, args=(n,))
    if not S.success:
        raise RuntimeError(S.message)
    y = S.y.reshape(2, 5 + n, 3, -1)
    return dict(t=(te - t0) / 365.25, x=y[0].transpose(2, 0, 1), v=y[1].transpose(2, 0, 1), nfev=int(S.nfev))


def mean_longitude(x, v, mu=GMP[0]):
    """(k, 3) ecliptic states -> a [AU], e, mean longitude [deg]."""
    r = np.linalg.norm(x, axis=1)
    a = 1 / (2 / r - (v * v).sum(1) / mu)
    h = np.cross(x, v)
    ev = np.cross(v, h) / mu - x / r[:, None]
    e = np.linalg.norm(ev, axis=1)
    hn = h / np.linalg.norm(h, axis=1)[:, None]
    nn = np.cross([0, 0, 1.0], hn)
    nn /= np.linalg.norm(nn, axis=1)[:, None]
    node = np.arctan2(nn[:, 1], nn[:, 0])
    peri = np.arctan2((np.cross(nn, ev) * hn).sum(1), (nn * ev).sum(1))
    nu = np.arctan2((np.cross(ev, x) * hn).sum(1), (ev * x).sum(1))
    E = 2 * np.arctan(np.sqrt(np.clip((1 - e) / (1 + e), 0, None)) * np.tan(nu / 2))
    return a, e, np.degrees(node + peri + E - e * np.sin(E)) % 360


def libration(t0, states, kyr=100.0, dt_out=20.0, rtol=1e-10, backend="internal"):
    """Integrate particles and classify each as 'L4', 'L5', 'escaped' (left the 1:1) or 'other'
    (horseshoe, circulating, or librating with a larger amplitude than the L4/L5 ranges).
    backend 'rebound': the integration with REBOUND WHFast (``external.rebound_integrate``), same analysis.
    Returns dict(summary, clones=[per particle: cls, centre, amp, lr_min, lr_max], t, lam_rel, a)."""
    t1 = time.time()
    if backend == "rebound":
        from .external import rebound_integrate
        R = rebound_integrate(t0, states, kyr * 1000, dt_out)
    else:
        R = integrate(t0, states, kyr * 1000, dt_out, rtol)
    xs, vs = R["x"] - R["x"][:, :1], R["v"] - R["v"][:, :1]          # heliocentric
    aN, _, lN = mean_longitude(xs[:, 4], vs[:, 4])
    out, LR, A = [], [], []
    for j in range(len(np.atleast_2d(states))):
        a, _, lam = mean_longitude(xs[:, 5 + j], vs[:, 5 + j])
        lr = (lam - lN) % 360
        esc = bool((np.abs(a - aN) > ESCAPE_DA).any())
        l4 = not esc and bool(((lr > L4_RANGE[0]) & (lr < L4_RANGE[1])).all())
        l5 = not esc and bool(((lr > L5_RANGE[0]) & (lr < L5_RANGE[1])).all())
        out.append(dict(cls="escaped" if esc else "L4" if l4 else "L5" if l5 else "other",
                        centre=float((lr.max() + lr.min()) / 2), amp=float((lr.max() - lr.min()) / 2),
                        lr_min=float(lr.min()), lr_max=float(lr.max()),
                        t_escape_yr=float(R["t"][np.argmax(np.abs(a - aN) > ESCAPE_DA)]) if esc else None))
        LR.append(lr)
        A.append(a)
    cls = [c["cls"] for c in out]
    lib = [c for c in out if c["cls"] in ("L4", "L5")]
    summary = dict(n=len(out), kyr=kyr, **{f"frac_{k}": cls.count(k) / len(cls) for k in ("L4", "L5", "escaped", "other")},
                   centre_median=float(np.median([c["centre"] for c in lib])) if lib else None,
                   amp_median=float(np.median([c["amp"] for c in lib])) if lib else None,
                   nominal=out[0], seconds=time.time() - t1, backend=backend,
                   **({"rebound": R["rebound"]} if "rebound" in R else {}))
    return dict(summary=summary, clones=out, t=R["t"], lam_rel=np.array(LR), a=np.array(A), a_neptune=aN)


def clones(state, n=20, rel=1e-6, seed=5, cov=None):
    """Nominal state plus n clones: Gaussian draws from ``cov`` if given, else tiny relative
    perturbations (a chaos check only)."""
    rng = np.random.default_rng(seed)
    state = np.asarray(state, float)
    if cov is not None:
        return np.r_[[state], rng.multivariate_normal(state, cov, n)]
    return np.r_[[state], state + rng.normal(0, 1, (n, 6)) * rel * np.r_[np.full(3, np.linalg.norm(state[:3])), np.full(3, np.linalg.norm(state[3:]))]]


# ---- dynamical classes (Gladman et al. 2008 as applied by OSSOS; DES variant as in Bernardinelli et al. 2022) ----
A_NEPTUNE = 30.07


def _resonances(abar):
    """Neptune resonances p:q (q <= 5, p/q <= 12, and 1:1) within 2% of the mean a."""
    out = [(1, 1)] + [(p, q) for q in range(1, 6) for p in range(q + 1, 12 * q + 1) if math.gcd(p, q) == 1]
    return [(p, q) for p, q in out if abs(A_NEPTUNE * (p / q) ** (2 / 3) - abar) < 0.02 * abar]


def _librates(phi):
    """One window: (librates, circular range [deg], circular mean [deg]). Librates = the angle does not cover the circle
    (range < 340 deg) and oscillates about its mean (>= 6 crossings)."""
    d = np.sort(np.degrees(phi) % 360)
    rng = 360 - np.diff(np.r_[d, d[0] + 360]).max()
    c = math.degrees(math.atan2(np.sin(phi).mean(), np.cos(phi).mean())) % 360
    u = np.unwrap(phi)
    s = np.sign(u - u.mean())
    return bool(rng < 340 and int((s[1:] != s[:-1]).sum()) >= 6), float(rng), c


def _circulates(phi, nb):
    """True if the unwrapped sequence of the angle's circular means over blocks of nb samples spans a full turn."""
    m = len(phi) // nb
    if m < 2:
        return False
    z = np.exp(1j * phi[:m * nb]).reshape(m, nb).mean(1)
    u = np.unwrap(np.angle(z))
    return bool(u.max() - u.min() >= 2 * np.pi)


def _resonance(a, lam, pom, lamN, win, nb):
    ok, best = ~np.isnan(a), None
    for p, q in _resonances(float(np.nanmean(a))):
        phi = p * lam - q * lamN - (p - q) * pom
        W = [_librates(phi[k:k + win]) if ok[k:k + win].all() else (False, 360.0, None) for k in range(0, len(a) - win + 1, win)]
        f = sum(w[0] for w in W) / len(W)
        if best is None or f > best["frac"]:
            L = [w for w in W if w[0]]
            best = dict(res=f"{p}:{q}", frac=f, amp=float(np.median([w[1] for w in L]) / 2) if L else None,
                        centre=float(np.median([w[2] for w in L])) if L else None, circ=_circulates(phi[ok], nb) if ok.all() else True)
    return best or dict(res=None, frac=0.0, amp=None, centre=None, circ=True)


def _rest(a0, e0, i0):
    if a0 * (1 - e0) < 7.35:
        return "inner (q < 7.35 au)"
    if a0 < A_NEPTUNE:
        return "Centaur"
    if e0 > 0.24:
        return "detached"
    if a0 < 39.4:
        return "inner classical"
    if a0 < 48.4:
        return "main classical " + ("cold" if i0 < 5 else "hot")
    return "outer classical"


def _resname(r):
    return ("Neptune Trojan " + ("L4" if r["centre"] < 180 else "L5")) if r["res"] == "1:1" else f"resonant {r['res']}"


def classify(run, tmax_yr=1e7):
    """Dynamical class of every clone of a long run (``external.rebound_classes_run``), first match wins:
    resonant p:q if >= 50% of the 1-Myr windows librate, the clone survives and the angle does not circulate (its
    100-kyr means never turn a full circle); Centaur if a0 < a_Neptune (q >= 7.35 AU); scattering if a varies by more
    than 1.5 AU within tmax_yr or the clone is removed; else inner (q < 7.35), detached (e0 > 0.24) or classical (inner
    < 39.4 AU, main to 48.4 AU, cold if i < 5 deg, outer). ``des``: the DES variant (>= 90% of windows librate,
    scattering if da/a0 > 0.0375). -> dict(clones=[per-clone dict(lab, des, da, removed, res, frac, amp, centre, circ)],
    cls, agree (fraction with the majority class), labels, des, des_agree)."""
    st = float(run["step_yr"])
    win, nb = int(round(1e6 / st)), int(round(1e5 / st))
    a, e, inc = (np.asarray(run[k], float) for k in ("a", "e", "i"))
    lam, pom, lamN, trm = (np.asarray(run[k], float) for k in ("lam", "pom", "lamN", "t_rm"))
    n10 = int(tmax_yr / st) + 1
    per = []
    for j in range(a.shape[1]):
        r = _resonance(a[:, j], lam[:, j], pom[:, j], lamN, win, nb)
        rm = not np.isnan(trm[j])
        rm10 = rm and trm[j] <= tmax_yr
        a0, e0, i0 = a[0, j], e[0, j], inc[0, j]
        da = float(np.nanmax(a[:n10, j]) - np.nanmin(a[:n10, j]))
        if r["frac"] >= 0.5 and not rm and not r["circ"]:
            lab = _resname(r)
        elif a0 < A_NEPTUNE and a0 * (1 - e0) >= 7.35:
            lab = "Centaur"
        elif rm10 or da > 1.5:
            lab = "scattering"
        else:
            lab = _rest(a0, e0, i0)
        if r["frac"] >= 0.9 and not rm:
            des = _resname(r)
        elif rm10 or da / a0 > 0.0375:
            des = "scattering"
        else:
            des = _rest(a0, e0, i0)
        per.append(dict(lab=lab, des=des, da=da, removed=float(trm[j]) if rm else None, **r))
    out = dict(clones=per)
    for key, name in (("lab", "cls"), ("des", "des")):
        labs = [p[key] for p in per]
        top = max(set(labs), key=labs.count)
        out[name], out[name + "_agree" if key == "des" else "agree"] = top, labs.count(top) / len(labs)
        if key == "lab":
            out["labels"] = {x: labs.count(x) for x in sorted(set(labs))}
    return out
