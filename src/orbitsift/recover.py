"""Seeded recovery: a known object with a short or old arc found again in the multi-year catalogue (the survey's 'lostrec',
frozen rule of 16 Nov 2026; see docs/guide-recover.md).

The published astrometry of one designated object is the seed of the growth stage (``growth``) instead of a triplet of
catalogue rows. The seed rows are appended to the catalogue as rows that no gate offers to another seed (level 1); the
kernel then does what it always does: orbit fit of the seed, rows of other nights inside the seed's error ellipse (the
corridor, 4 sigma; when it holds more than ``maxc`` rows the largest ellipse searched is halved, down to ``rcapmin``),
grouping, joint fit, attachment night by night. The frozen decision rule counts only the catalogue's own nights:

- n = distinct catalogue nights of a set; dchi = (chi2 of the joint fit - chi2 of the seed alone) / (2 x catalogue rows - 2);
- P* = 1 - exp(-T x P(Poisson(fpr) >= n - 2)), T = the number of sets the same seed produced in the same pass (its trials);
- proposal: n >= 4, dchi <= 3, P* <= 0.05; one per seed (most nights, then lowest dchi); a second passing set sharing no
  row makes the seed ambiguous (no proposal); n = 3 with the same limits is a hint only.

Steps (arrays in and out; nothing here touches the network; ``known.get_obs`` fetches published rows by designation):

1. ``published``: MPC get-obs (ADES_DF) rows -> time-sorted optical rows from fixed ground sites, sigma model, V.
2. ``distances`` + ``seed``: the rows moved to the survey's CTIO topocentre (site parallax at the object's distance).
3. ``search``: catalogue + seeds -> sets with n, dchi, P*, T (real or a shift control: only the catalogue rows move).
4. ``decide``: the frozen rule -> proposal / hint / ambiguous / none per seed.
``selftest`` is the survey's own check (``lr.py self``): a synthetic object seeded from a 40-day arc 12 years earlier.
"""
import datetime as _dt
import math

import numpy as np

from . import growth

AU = 149597870.7
LAT, LON = math.radians(-30.1652), -70.8150              # the growth kernel's CTIO (multiyear.CTIO)
RE = 6378.137 / AU
# MPC band -> V (the survey's offsets)
BAND = dict(V=0.0, R=0.4, I=0.8, B=-0.8, g=-0.35, r=0.14, i=0.32, z=0.26, y=0.32, w=-0.13, c=-0.05, o=0.33, G=0.28, C=0.4, W=0.4,
            L=0.2, Y=0.7, U=-1.3, u=-2.5)
EARTH_SPAN = (47800.0, 61600.0)                          # MJD range of the Earth table (seeds from 1989 to catalogues of 2027)
SPACE = ("247", "270", "275", "C49", "C50", "C51", "C52", "C53", "C54", "C55", "C56", "C57", "C59", "250", "258", "274")


def preset(name="lostrec"):
    """The frozen recovery rule (presets/lostrec.json; sha256 checked)."""
    return growth.preset(name)


# ---------------------------------------------------------------- published astrometry -> seed
def sigma_of(year, rms=None):
    """Seed sigma [arcsec]: 0.45 before 2005, 0.35 in 2005-2009, 0.20 from 2010 (1-d scatter of published rows about
    the truth orbit, measured on the survey's development half), the ADES rms if larger; never below 0.20."""
    return max(0.2, rms or 0.0, 0.45 if year < 2005 else 0.35 if year < 2010 else 0.2)


def _site(stn):
    from . import orbit
    if stn in SPACE:
        return None
    try:
        s = orbit.site_constants(stn)
    except ValueError:
        return None
    return None if s[1] == s[2] == 0 and stn != "500" else s


def published(rows):
    """MPC get-obs ADES_DF rows (``known.get_obs``; also the survey's [{'ADES_DF': rows}]) -> dict of time-sorted arrays
    mjd (UTC), ra, dec, sig [arcsec], stn, V (band-corrected, nan if none), disc. Kept: optical rows, not radar or
    occultation, not deprecated, from a site with a fixed ground position; exact repeats once."""
    if rows and isinstance(rows[0], dict) and "ADES_DF" in rows[0]:
        rows = rows[0]["ADES_DF"]
    out = []
    for r in rows:
        if r.get("Obstype", "optical") != "optical" or r.get("mode") in ("RAD", "OCC") or not r.get("ra") or r.get("deprecated") \
                or _site(r.get("stn")) is None:
            continue
        t = _dt.datetime.fromisoformat(r["obstime"].replace("Z", "").replace(" ", "T")[:26])
        mjd = (t - _dt.datetime(1858, 11, 17)).total_seconds() / 86400
        rms = max(float(r["rmsra"]), float(r["rmsdec"])) if r.get("rmsra") and r.get("rmsdec") else None
        V = float(r["mag"]) + BAND.get((r.get("band") or "").strip(), 0.0) if r.get("mag") else float("nan")
        out.append((mjd, float(r["ra"]), float(r["dec"]), sigma_of(t.year, rms), r["stn"], V, r.get("disc") == "*"))
    out.sort()
    out = [o for k, o in enumerate(out) if k == 0 or o[:3] != out[k - 1][:3]]
    col = lambda j, dt=float: np.array([o[j] for o in out], dt)
    return dict(mjd=col(0), ra=col(1), dec=col(2), sig=col(3), stn=[o[4] for o in out], V=col(5), disc=col(6, bool))


def _geo(lon, rc, rs, mjd_utc):
    lst = np.radians((280.46061837 + 360.98564736629 * (np.asarray(mjd_utc, float) - 51544.5)) % 360 + lon)
    return np.stack([RE * rc * np.cos(lst), RE * rc * np.sin(lst), np.full_like(lst, RE * rs)], -1)


def _ctio(mjd_utc):
    return _geo(LON, 0.9984 * math.cos(LAT), 0.9984 * math.sin(LAT), mjd_utc)


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def to_ctio(ra, dec, mjd, stn, delta):
    """Directions seen from MPC sites stn at distance delta [au] -> directions seen from the kernel's CTIO at the same
    UTC times (site parallax; the kernel computes its own topocentre for every row)."""
    g = np.asarray(delta)[:, None] * _unit(ra, dec) + np.array([_geo(*_site(s), t) for s, t in zip(stn, mjd)]).reshape(-1, 3) - _ctio(mjd)
    d = np.linalg.norm(g, axis=1)
    return np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360, np.degrees(np.arcsin(g[:, 2] / d))


def distances(o, state=None):
    """Heliocentric-ish r and geocentric delta [au] of the object at the published rows o: from ``state`` = (x0 (3,),
    v0 (3,), t0 JD TDB) if given (e.g. an MPC orbit, ``known.mpc_orbits``), else from the library's own fit of the rows.
    r is barycentric (used only for the H fallback of V)."""
    from . import orbit
    arc = orbit.Arc(o["mjd"], o["ra"], o["dec"], o["sig"], list(o["stn"]))
    if state is None:
        f = orbit.fit(arc)
        if f is None:
            raise ValueError("no bound orbit fits the published rows")
        state = (f.x0, f.v0, f.t0)
    x0, v0, t0 = state
    jd, ob = orbit.observer(o["mjd"], "500")
    lt = 0.0
    for _ in range(3):
        p = orbit.kepler(x0, v0, jd - t0 - lt)[0]
        d = np.linalg.norm(p - ob, axis=1)
        lt = d / orbit.C_AU_D
    return np.linalg.norm(p, axis=1), d


def seed(o, r, delta, key="", H=None, sel=slice(None)):
    """One seed from published rows o (``published``; rows sel) and the object's distances (``distances``): positions
    moved to the kernel's CTIO, sigma, one V (median of the band-corrected magnitudes, else H + 5 log10(r delta)),
    g0 = 1 / median delta."""
    mjd = o["mjd"][sel]
    r, dl = np.asarray(r)[sel], np.asarray(delta)[sel]
    ra, dec = to_ctio(o["ra"][sel], o["dec"][sel], mjd, np.array(o["stn"])[sel], dl)
    V = o["V"][sel]
    Vh = H + 5 * np.log10(np.median(r) * np.median(dl)) if H is not None else float("nan")
    Vs = float(np.nanmedian(V)) if np.isfinite(V).any() else float(Vh)
    if not np.isfinite(Vs):
        raise ValueError(f"{key}: no magnitude in the published rows and no H")
    return dict(key=key, mjd=mjd.tolist(), ra=ra.tolist(), dec=dec.tolist(), sig=o["sig"][sel].tolist(), V=Vs, g0=float(1 / np.median(dl)),
                arc=float(mjd[-1] - mjd[0]), nights=len(set(np.floor(mjd - 0.5))), nrows=len(mjd), t0=float(mjd[0]), t1=float(mjd[-1]),
                stn=sorted(set(np.array(o["stn"])[sel])))


# ---------------------------------------------------------------- search
def with_seeds(cat, S):
    """Catalogue + the seed rows (level 1, their own exposure ids, night = floor(mjd - 0.5)) -> (catalogue, seeds for
    ``growth.run``)."""
    n = len(cat["ra"])
    cols = ("ra", "dec", "mjd", "V", "sig", "exp", "night", "lvl")
    c = {k: [np.asarray(cat[k])] for k in cols}
    seeds, e0 = [], int(np.max(cat["exp"])) + 1
    for s in S:
        k = len(s["mjd"])
        mjd = np.array(s["mjd"])
        seeds.append((np.arange(n, n + k), s["g0"], 0.0))
        for key, v in (("ra", s["ra"]), ("dec", s["dec"]), ("mjd", mjd), ("V", np.full(k, s["V"], "f4")), ("sig", np.array(s["sig"], "f4")),
                       ("exp", np.arange(e0, e0 + k, dtype=np.int32)), ("night", np.floor(mjd - 0.5).astype(np.int32)), ("lvl", np.ones(k, np.int32))):
            c[key].append(np.asarray(v))
        n += k
        e0 += k
    return {k: np.concatenate(v) for k, v in c.items()}, seeds


def _seasons(t, gap=120.0):
    t = np.sort(t)
    return 1 + int((np.diff(t) > gap).sum()) if len(t) else 0


def search(cat, S, earth, par=None, control=None, threads=4, minrows=4):
    """One pass of every seed in S (``seed`` dicts) over catalogue cat (dict ra, dec, mjd, V, sig, exp, night; key
    optional: the row ids reported) -> dict(seeds (per seed: key, arc, nights, nrows, chi0), sets (per set: seed, n =
    catalogue nights, nrow, chi2, chi0, dchi, chi2nu, fpr, rms, seas, span, gamma; with ids, det, q, tref when n >= 3 or
    real), stat, par). control 'shiftN': the catalogue rows are moved (``growth.shift``), the seed rows are not. Seeds
    with fewer than minrows rows are not searched (no degree of freedom)."""
    p = dict(preset()["rule"]["growth"] if par is None else par)
    S = [s for s in S if s["nrows"] >= minrows]
    n0 = growth.control_seed(control)
    cat = {k: np.asarray(v) for k, v in cat.items()}
    c = dict(cat, lvl=np.zeros(len(cat["ra"]), np.int32))          # every catalogue row usable (rawgate)
    if n0 is not None:
        c = growth.shift(c, n0)
    N = len(c["ra"])
    full, seeds = with_seeds(c, S)
    f0, _ = growth.run(full, seeds, earth, dict(p, fitonly=1), threads)
    chi0 = {o["seed"]: (o["chi2"], o["q"][4], o["rms"]) for o in f0}
    out, st = growth.run(full, seeds, earth, p, threads)
    ids = c["key"] if "key" in c else np.arange(N)
    res = []
    for o in out:
        r = np.array(o["rows"])
        ours = r[r < N]
        nts = np.unique(full["night"][ours])
        c0 = chi0.get(o["seed"], (np.nan,))[0]
        d = dict(seed=o["seed"], key=S[o["seed"]]["key"], n=len(nts), nrow=len(ours), chi2=o["chi2"], chi0=c0,
                 dchi=(o["chi2"] - c0) / max(1, 2 * len(ours) - 2), chi2nu=o["chi2nu"], fpr=o["fpr"], rms=o["rms"],
                 seas=_seasons(full["mjd"][ours]), span=float(np.ptp(full["mjd"][ours])) if len(ours) else 0.0, gamma=o["q"][4])
        if len(nts) >= 3 or n0 is None:
            d.update(ids=[int(v) for v in ids[ours]], det=[[float(full[k][i]) for k in ("ra", "dec", "mjd", "V", "sig")] for i in ours],
                     q=o["q"], tref=o["tref"], z=o["z"])
        res.append(d)
    meta = [dict(key=s["key"], arc=s["arc"], nights=s["nights"], nrows=s["nrows"], t0=s["t0"], t1=s["t1"], V=s["V"], g0=s["g0"],
                 fit=chi0.get(k)) for k, s in enumerate(S)]
    return dict(seeds=meta, sets=res, stat=st, par=p, rows=N, control=control or "real")


# ---------------------------------------------------------------- decision
def _tail(mu, k):
    if k <= 0:
        return 1.0
    t = s = math.exp(-mu)
    for j in range(1, k):
        t *= mu / j
        s += t
    return max(0.0, 1.0 - s)


def pstar(s, T):
    """P* of a set with T trials: 1 - exp(-T x P(Poisson(fpr) >= n - 2))."""
    return 1.0 - math.exp(-max(1, T) * _tail(s["fpr"], s["n"] - 2))


def decide(res, rule=None):
    """The frozen rule on a ``search`` result -> one entry per seed with a passing set: kind 'proposal' (n >= nmin),
    'hint' (n = 3, nothing with more nights passing) or 'ambiguous' (a second passing set shares no row), with the best
    set's n, nrow, dchi, fpr, pstar, T, chi2nu, seas, span, r_au, ids, det."""
    rule = dict(preset()["rule"]["decision"] if rule is None else rule)
    by = {}
    for s in res["sets"]:
        by.setdefault(s["seed"], []).append(s)
    out = []
    for k, m in enumerate(res["seeds"]):
        sets = by.get(k, [])
        T = len(sets)
        for nmin, kind in ((rule["nmin"], "proposal"), (rule["hint_nmin"], "hint")):
            ok = [s for s in sets if s["n"] >= nmin and s["dchi"] <= rule["dchi"] and pstar(s, T) <= rule["pmax"] and "ids" in s]
            if not ok:
                continue
            b = min(ok, key=lambda s: (-s["n"], s["dchi"]))
            ids = set(b["ids"])
            rival = any(not (ids & set(s["ids"])) for s in ok)
            if kind == "hint" and b["n"] != rule["hint_nmin"]:
                break
            out.append(dict(key=m["key"], kind="ambiguous" if rival and kind == "proposal" else kind, n=b["n"], nrow=b["nrow"],
                            dchi=b["dchi"], fpr=b["fpr"], pstar=pstar(b, T), T=T, chi2nu=b["chi2nu"], seas=b["seas"], span=b["span"],
                            r_au=1 / b["gamma"], rival=rival, npass=len(ok), ids=b["ids"], det=b["det"], q=b["q"], tref=b["tref"],
                            seed_t0=m["t0"], seed_t1=m["t1"], seed_arc=m["arc"], seed_nights=m["nights"], seed_V=m["V"]))
            break
    return out


# ---------------------------------------------------------------- self-check (the survey's lr.py self)
_TDB, _CL = 69.184 / 86400, 173.14463267424034


def _hermite(t, T, X, V):
    t = np.asarray(t, float)
    dt = T[1] - T[0]
    j = np.clip(((t - T[0]) // dt).astype(int), 0, len(T) - 2)
    s = ((t - T[j]) / dt)[..., None]
    return (2 * s**3 - 3 * s**2 + 1) * X[j] + (s**3 - 2 * s**2 + s) * V[j] * dt + (-2 * s**3 + 3 * s**2) * X[j + 1] + (s**3 - s**2) * V[j + 1] * dt


def _radec(posfun, mjd_utc, earth):
    """Astrometric direction from the kernel's CTIO of a body posfun(tdb) (light time, 3 iterations)."""
    tdb = np.asarray(mjd_utc, float) + _TDB
    lst = np.radians((280.46061837 + 360.98564736629 * (tdb - _TDB - 51544.5)) % 360 + LON)
    o = _hermite(tdb, earth["t"], earth["P"], earth["V"]) + RE * 0.9984 * np.stack([np.cos(LAT) * np.cos(lst), np.cos(LAT) * np.sin(lst),
                                                                                     np.full_like(lst, np.sin(LAT))], -1)
    lt = 0.0
    for _ in range(3):
        g = posfun(tdb - lt) - o
        dl = np.linalg.norm(g, axis=-1)
        lt = dl / _CL
    return np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360, np.degrees(np.arcsin(g[:, 2] / dl)), dl


def _kepler_pos(el, mu):
    a, e = el["a"], el["e"]
    i, Om, w, M0 = (np.radians(el[k]) for k in ("i", "Om", "w", "M0"))
    n, eps = np.sqrt(mu / a**3), np.radians(84381.448 / 3600)
    Pv = np.array([np.cos(Om) * np.cos(w) - np.sin(Om) * np.sin(w) * np.cos(i), np.sin(Om) * np.cos(w) + np.cos(Om) * np.sin(w) * np.cos(i),
                   np.sin(w) * np.sin(i)])
    Qv = np.array([-np.cos(Om) * np.sin(w) - np.sin(Om) * np.cos(w) * np.cos(i), -np.sin(Om) * np.sin(w) + np.cos(Om) * np.cos(w) * np.cos(i),
                   np.cos(w) * np.sin(i)])
    R = np.array([[1, 0, 0], [0, np.cos(eps), -np.sin(eps)], [0, np.sin(eps), np.cos(eps)]])

    def f(t):
        M = M0 + n * (np.asarray(t, float) - el["t0"])
        E = M.copy()
        for _ in range(50):
            E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        return (a * (np.cos(E) - e))[:, None] * (R @ Pv) + (a * np.sqrt(1 - e * e) * np.sin(E))[:, None] * (R @ Qv)
    return f


def selftest(earth, threads=2):
    """The survey's self-check (lr.py self): an object at a = 43 au seeded from 6 rows over 40 d in 2003 (sigma 0.3"),
    its 5 single nights of 2014-2018 among ~9 M uniform rows. Real: the largest set holds exactly its 5 rows. Shift
    control: no set with 5 nights. earth: ``growth.earth_table(kernel, 47800, 61600)``. -> list of two result dicts."""
    par = preset()["rule"]["growth"]
    par = dict(par, rcap=180000.0, rcapmin=20000.0, dmag=1.0)      # lr.py's start values (the self-check predates the freeze)
    rng = np.random.default_rng(3)
    el = dict(a=43.0, e=0.07, i=4.0, Om=30.0, w=200.0, M0=120.0, t0=57000.0)
    pf = _kepler_pos(el, earth["GM"])
    ts = 52900 + np.array([0.3, 0.35, 12.3, 12.34, 40.3, 40.33])
    tn = np.array([56900.3, 57250.3, 57640.3, 58000.3, 58380.3])
    ra, dec, _ = _radec(pf, np.r_[ts, tn], earth)
    nights = np.sort(rng.choice(np.arange(56800, 58450), 150, replace=False))
    nights = np.union1d(nights, np.floor(tn - 0.5).astype(int))
    a0, a1, d0, d1 = ra[6:].min() - 1.5, ra[6:].max() + 1.5, dec[6:].min() - 1, dec[6:].max() + 1
    npn = int(40 * (a1 - a0) * (d1 - d0))
    c = dict(ra=rng.uniform(a0, a1, npn * len(nights)), dec=rng.uniform(d0, d1, npn * len(nights)),
             mjd=np.repeat(nights + 0.8, npn) + rng.uniform(-0.05, 0.05, npn * len(nights)))
    c["ra"] = np.r_[c["ra"], ra[6:] + rng.normal(0, 0.1 / 3600, 5)]
    c["dec"] = np.r_[c["dec"], dec[6:] + rng.normal(0, 0.1 / 3600, 5)]
    c["mjd"] = np.r_[c["mjd"], tn]
    n = len(c["ra"])
    c.update(V=np.full(n, 22.5, "f4"), sig=np.full(n, 0.12, "f4"), exp=np.r_[np.arange(n - 5) // 50, 10**8 + np.arange(5)].astype(np.int32),
             night=np.floor(c["mjd"] - 0.5).astype(np.int32), lvl=np.zeros(n, np.int32))
    s = dict(mjd=ts.tolist(), ra=(ra[:6] + rng.normal(0, 0.3 / 3600, 6)).tolist(), dec=(dec[:6] + rng.normal(0, 0.3 / 3600, 6)).tolist(),
             sig=[0.3] * 6, V=22.4, g0=1 / 41.0)
    out = []
    for mode in ("real", "shift"):
        cc = growth.shift(c, 1) if mode == "shift" else c
        cat, seeds = with_seeds(cc, [s])
        sets, st = growth.run(cat, seeds, earth, par, threads)
        best = max(sets, key=lambda o: len(o["rows"]), default=None)
        ours = sorted(i for i in best["rows"] if i < n) if best else []
        nmax = max((len(np.unique(cat["night"][[i for i in o["rows"] if i < n]])) for o in sets), default=0)
        r = dict(mode=mode, rows=n, sets=len(sets), largest_ours=len(ours), largest_true=sum(i >= n - 5 for i in ours), max_nights=nmax,
                 fit4=st["fit4"])
        r["ok"] = (len(ours) == 5 and r["largest_true"] == 5) if mode == "real" else nmax < 5
        out.append(r)
    return out


def orbit_change(o, det, site="W84", sigma=0.15, samples=300):
    """The library's own orbit of the published rows o alone and with the linked catalogue rows det ([ra, dec, mjd, ...];
    NSC times as in the catalogue) -> dict(before, after) each with rows, rms ["], a and sigma(a) [au] (heliocentric, linear
    samples), arc [d]. A summary for the user; the survey's numbers came from Find_Orb (published + linked rows)."""
    from . import orbit

    def one(mjd, ra, dec, sig, stn):
        arc = orbit.Arc(mjd, ra, dec, sig, stn)
        f = orbit.fit(arc)
        if f is None:
            return None
        X = orbit.sample(arc, f, n=samples, method="linear")
        a = np.array([orbit.helio_elements(x[:3], x[3:], f.t0)["a"] for x in X])
        return dict(rows=len(mjd), rms=round(f.rms, 3), a=float(a[0]), sigma_a=float(np.std(a[1:])), arc_days=round(float(np.ptp(mjd)), 1))
    d = np.array(det, float).reshape(-1, 5)[:, :3]
    return dict(before=one(o["mjd"], o["ra"], o["dec"], o["sig"], list(o["stn"])),
                after=one(np.r_[o["mjd"], d[:, 2]], np.r_[o["ra"], d[:, 0]], np.r_[o["dec"], d[:, 1]], np.r_[o["sig"], np.full(len(d), sigma)],
                          list(o["stn"]) + [site] * len(d)))


def corridor_tiles(o, t0, t1, margin=0.5, state=None):
    """Whole-degree tiles (multiyear.tile_id) within margin [deg] of the nominal track of published rows o (``published``)
    between MJD t0 and t1: what the catalogue must hold. The search itself is bounded by the kernel's error ellipse, which
    for an arc of weeks is usually well under a degree; check the result's 'stat' (capskip, shrunk) and widen if needed."""
    from . import multiyear, orbit
    arc = orbit.Arc(o["mjd"], o["ra"], o["dec"], o["sig"], list(o["stn"]))
    if state is None:
        f = orbit.fit(arc)
        if f is None:
            raise ValueError("no bound orbit fits the published rows")
        state = (f.x0, f.v0, f.t0)
    t = np.arange(float(t0), float(t1) + 1, 1.0)
    ra, de = orbit.predict(np.r_[state[0], state[1]], state[2], t, site="500")
    ra, de = ra[0] % 360, de[0]
    g = np.linspace(-margin, margin, max(3, int(np.ceil(2 * margin / 0.1)) + 1))
    dr, dd = (x.ravel() for x in np.meshgrid(g, g))
    R = ra[:, None] + dr[None, :] / np.maximum(np.cos(np.radians(de)), 0.05)[:, None]
    D = de[:, None] + dd[None, :]
    out = {multiyear.tile_id(a, d) for a, d in set(zip(np.floor(R % 360).astype(int).ravel().tolist(), np.floor(D).astype(int).ravel().tolist()))}
    return sorted(out)
