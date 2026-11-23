"""Known objects: small-body identification (JPL sb_ident, or IMCCE SkyBoT) and JPL Horizons ephemerides.

Always check survivors against known objects with a *wide* search: objects with poor orbits can be
degrees away from their nominal prediction after a decade.
"""
import json
import re
import time
import urllib.parse

import numpy as np

from . import net

SB_IDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"


def _sexa(x):
    sg = "-" if x < 0 else ""
    t = round(abs(x) * 36000)                          # tenths of a second: never prints 60.0
    return f"{sg}{t // 36000:02d}-{t // 600 % 60:02d}-{t % 600 / 10:04.1f}"


def _deg(s, hours=False):
    """Sexagesimal 'hh mm ss.s' / '+dd:mm:ss' (any separators) -> degrees."""
    v = [float(x) for x in re.findall(r"\d+(?:\.\d*)?", s)][:3]
    x = v[0] + (v[1] if len(v) > 1 else 0) / 60 + (v[2] if len(v) > 2 else 0) / 3600
    return (-x if s.strip().startswith("-") else x) * (15 if hours else 1)


def _sep(ra1, dec1, ra2, dec2):
    """Angular distance [arcsec]."""
    r = np.radians
    c = np.sin(r(dec1)) * np.sin(r(dec2)) + np.cos(r(dec1)) * np.cos(r(dec2)) * np.cos(r(ra1 - ra2))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))) * 3600)


def identify(ra, dec, mjd_utc, site="W84", half_width=0.05, max_dist=300.0, backend="jpl", two_pass=False, allow=False):
    """Known small bodies near (ra, dec) [deg] at a UTC MJD seen from an MPC site.

    half_width: half size of the search box [deg]; max_dist: keep objects within this many arcsec.
    Returns [(name, distance from centre ["], V)], nearest first. backend 'jpl': the two-body first pass
    of sb_ident (~1' accuracy for a TNO a decade from its orbit epoch; can take minutes per field);
    'skybot': IMCCE SkyBoT cone search of radius half_width x sqrt(2) (seconds; same kind of answer).
    two_pass (jpl): sb_ident's second pass, a numerical integration of every object beyond 5.5 AU to the epoch (exact to
    ~0.1" where the first pass can be off by arcminutes; slower).

    Unless net.OUTBOUND is "exact", the service is asked about the whole 1 deg tile holding (ra, dec) (``net.snap``,
    box/cone grown to cover the caller's), and objects are kept here by their distance from (ra, dec). The service
    still learns the tile and the epoch: only with ``allow`` (the caller's per-run flag; ``net.require``)."""
    if backend not in ("jpl", "skybot"):
        raise ValueError(f"unknown identify backend {backend!r}")
    net.require("ident", allow)
    qra, qdec, grow = (ra, dec, 0.0) if net.exact() else net.snap(ra, dec)
    if backend == "skybot":
        return _skybot(ra, dec, qra, qdec, mjd_utc, site, half_width * 2 ** 0.5, grow, max_dist)
    hw = round(half_width + grow, 3) if grow else half_width   # RA half width grown by 1/cos(Dec): covers the cell in either convention
    rhw = round(hw / np.cos(np.radians(min(89.0, abs(qdec) + grow))), 3) if grow else hw
    q = urllib.parse.urlencode({"mpc-code": site, "obs-time": f"{mjd_utc + 2400000.5:.5f}",
                                "fov-ra-center": _sexa(qra / 15), "fov-dec-center": _sexa(qdec),
                                "fov-ra-hwidth": rhw, "fov-dec-hwidth": hw,
                                **({"two-pass": "true", "suppress-first-pass": "true", "mag-required": "false",
                                    "sb-cdata": json.dumps({"AND": ["a|GT|5.5"]})} if two_pass else {})})
    r = json.loads(net.fetch(f"{SB_IDENT}?{q}", timeout=600))
    k = "second" if two_pass else "first"
    f = r.get(f"fields_{k}", [])
    rows = [dict(zip(f, x)) for x in r.get(f"data_{k}_pass", [])]
    ka, kd = (next(c for c in f if c.startswith(p)) for p in ("Astrometric RA", "Astrometric Dec")) if rows else (None, None)
    out = []
    for x in rows:
        a, d = _deg(x[ka], hours=True), _deg(x[kd])
        dra = ((a - ra + 180) % 360 - 180) * np.cos(np.radians(dec))
        if abs(dra) <= half_width and abs(d - dec) <= half_width and _sep(a, d, ra, dec) < max_dist:     # the caller's box
            out.append((x["Object name"].strip(), round(_sep(a, d, ra, dec), 2), x.get("Visual magnitude (V)")))
    return sorted(out, key=lambda x: x[1])


def _skybot(ra, dec, qra, qdec, mjd_utc, site, radius, grow, max_dist):
    q = urllib.parse.urlencode({"-ep": f"{mjd_utc + 2400000.5:.6f}", "-ra": f"{qra:.7f}", "-dec": f"{qdec:.7f}",
                                "-rd": f"{radius + grow:.5f}", "-mime": "text", "-output": "basic", "-loc": site, "-filter": "0",
                                "-objFilter": "111", "-refsys": "EQJ2000", "-from": "orbitsift"})
    out = []
    for line in net.fetch(f"{SKYBOT}?{q}", timeout=300).decode(errors="replace").splitlines():
        c = [x.strip() for x in line.split("|")]
        if line.startswith("#") or len(c) < 8:
            continue                                   # Num | Name | RA | DE | Class | Mv | Err | d(arcsec) | ...
        name = c[1] if c[0] in ("-", "") else f"{c[0]} ({c[1]})"
        d = _sep(_deg(c[2], hours=True), _deg(c[3]), ra, dec)
        if d < max_dist and d <= radius * 3600:
            out.append((name, round(d, 3), c[5]))
    return sorted(out, key=lambda x: x[1])


def horizons(target, mjd_utc, site="W84"):
    """Astrometric RA, Dec [deg], distance [AU] and V of ``target`` (Horizons COMMAND syntax, e.g.
    '2011 MV11;' or 'DES=2014 UZ224;') at UTC MJDs -> array (n, 4)."""
    mjd_utc = np.atleast_1d(np.asarray(mjd_utc, float))
    order = np.argsort(mjd_utc)
    out = []
    for k in range(0, len(mjd_utc), 40):               # Horizons TLIST: keep URLs short
        m = mjd_utc[order][k:k + 40]
        p = {"format": "json", "COMMAND": f"'{target}'", "CENTER": f"'{site}'", "EPHEM_TYPE": "OBSERVER",
             "TLIST": " ".join(f"{x + 2400000.5:.6f}" for x in m), "TIME_TYPE": "UT", "QUANTITIES": "'1,9,20'",
             "CSV_FORMAT": "YES", "ANG_FORMAT": "DEG", "OBJ_DATA": "NO", "EXTRA_PREC": "YES"}
        res = json.loads(net.fetch(f"{HORIZONS}?{urllib.parse.urlencode(p)}", timeout=120))["result"]
        if "$$SOE" not in res:
            raise net.ServiceError("Horizons: " + res[:500])
        for line in res.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
            c = [x.strip() for x in line.split(",")]
            out.append([float(c[3]), float(c[4]), float(c[7]), float(c[5]) if c[5] not in ("", "n.a.") else np.nan])
    out = np.array(out)
    return out[np.argsort(order)]


SBDB_QUERY = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
SBDB_FIELDS = ("full_name", "e", "q", "i", "om", "w", "ma", "epoch", "data_arc", "condition_code")


def sbdb_outer(refresh=False):
    """Every TNO and Centaur in JPL's SBDB, one-opposition orbits included: rows of SBDB_FIELDS (heliocentric ecliptic
    elements at each object's own epoch, JD TDB). Cached in <cache>/known/sbdb_outer.json; refresh=True downloads again
    (recent discoveries appear every week)."""
    from . import config
    path = config.cache_dir() / "known" / "sbdb_outer.json"
    if refresh or not path.exists():
        q = urllib.parse.urlencode({"fields": ",".join(SBDB_FIELDS), "sb-class": "TNO,CEN"})
        r = json.loads(net.fetch(f"{SBDB_QUERY}?{q}", timeout=600))
        path.parent.mkdir(parents=True, exist_ok=True)
        net.save(path, json.dumps(dict(fields=r["fields"], data=r["data"])))
    d = json.loads(path.read_text())
    return [dict(zip(d["fields"], row)) for row in d["data"]]


def _sun_many(jd):
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    return get_body_barycentric("sun", Time(np.asarray(jd, float), format="jd", scale="tdb")).xyz.to("au").value.T


def screen(states, t0, rows=None, margin_deg=0.05, max_dr=2.0):
    """Inverse identity screen: every catalogue orbit (``rows``, default ``sbdb_outer()``) is placed where its own elements
    put it at its own epoch, and compared with ``states`` (nominal first, then clones; barycentric equatorial at t0 JD
    TDB, e.g. ``orbit.sample``) propagated (two-body) to that epoch, seen from the Sun. A hit is within the clones' 99%
    angle + ``margin_deg`` of the nominal direction and within ``max_dr`` AU in distance: no ephemeris error enters, so
    it catches objects whose short-arc orbits put them far from a backward check (recent discoveries).
    -> hits [dict(name, ang_deg, cloud99_deg, dr_au, epoch, arc_days, U)], nearest first."""
    from . import orbit
    rows = sbdb_outer() if rows is None else rows
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else np.nan
    ok = [r for r in rows if num(r, "e") < 0.995 and np.isfinite(num(r, "ma")) and np.isfinite(num(r, "epoch"))]
    if not ok:
        return []
    ep = np.array([num(r, "epoch") for r in ok])
    P = np.array([orbit.state_from_elements(num(r, "q") / (1 - num(r, "e")), num(r, "e"), num(r, "i"), num(r, "om"), num(r, "w"),
                                            num(r, "ma"), num(r, "epoch"))[:3] for r in ok])
    ue, inv = np.unique(ep, return_inverse=True)
    S = np.atleast_2d(states)
    sun = _sun_many(ue)
    Q = orbit.kepler(S[:, :3], S[:, 3:], ue - t0) - sun[None]          # (k, n_epochs, 3) heliocentric
    Q = Q[:, inv]
    P = P - sun[inv]
    nq, nr = np.linalg.norm(Q, axis=2), np.linalg.norm(P, axis=1)
    ang = np.degrees(np.arccos(np.clip((Q[0] * P).sum(1) / (nq[0] * nr), -1, 1)))
    cl = np.degrees(np.arccos(np.clip((Q * Q[:1]).sum(2) / (nq * nq[:1]), -1, 1)))
    spread = np.percentile(cl, 99, axis=0) if len(S) > 1 else np.zeros(len(ok))
    dr = np.abs(nq - nr[None]).min(0)
    hit = np.flatnonzero((ang < spread + margin_deg) & (dr < max_dr))
    out = [dict(name=ok[j]["full_name"].strip(), ang_deg=float(ang[j]), cloud99_deg=float(spread[j]), dr_au=float(dr[j]),
                epoch=float(ep[j]), arc_days=num(ok[j], "data_arc"), U=ok[j].get("condition_code")) for j in hit]
    return sorted(out, key=lambda x: x["ang_deg"])


def forward(states, t0, mjd_utc, site="500", backend="jpl", allow=False):
    """Forward check: predict the nominal orbit and clones (``states`` at t0, as in ``screen``) to a recent date
    ``mjd_utc`` and list the known objects inside the clones' 99% extent + 70" (sb_ident second pass, or SkyBoT).
    -> dict(ra, dec, ext99_arcsec, half_width_deg, known=[(name, distance ["], V)])."""
    from . import orbit
    ra, dec = orbit.predict(np.atleast_2d(states), t0, np.array([mjd_utc]), site)
    ra, dec = ra[:, 0], dec[:, 0]
    sep = np.hypot(((ra - ra[0] + 180) % 360 - 180) * np.cos(np.radians(dec[0])), dec - dec[0]) * 3600
    ext = float(np.percentile(sep, 99)) if len(sep) > 1 else 0.0
    hw = min(1.5, max(0.05, (ext + 70) / 3600))
    k = identify(float(ra[0]), float(dec[0]), mjd_utc, site, half_width=hw, max_dist=ext + 70, backend=backend, two_pass=True,
                 allow=allow)
    return dict(ra=float(ra[0]), dec=float(dec[0]), ext99_arcsec=ext, half_width_deg=hw, known=k)


# ---------------------------------------------------------------- the check at the designated objects' own epochs
# A cone at OUR epochs misses designated objects with arcs of days to weeks: their ephemeris years away is off by far
# more than any cone. ``check`` goes the other way round: OUR orbit is propagated to THEIR observed interval and
# compared there with their MPC orbit (bulk files, local), then linked locally, then decided with their published
# astrometry (MPC get-obs by designation) in a joint fit. Nothing about the user's objects is sent anywhere: the only
# requests are the bulk catalogue downloads and get-obs queries by the designation of already-designated objects.
MPC_URLS = {"Distant.txt": "https://minorplanetcenter.net/iau/MPCORB/Distant.txt",
            "MPCORB.DAT.gz": "https://minorplanetcenter.net/iau/MPCORB/MPCORB.DAT.gz"}
GET_OBS = "https://data.minorplanetcenter.net/api/get-obs"
CHECK = dict(clones=40, chi=5.0, sig_floor_deg=0.01, near_deg=5.0, b_deg=0.3, pole_deg=1.0, link_starts=20, link_rms=2.0,
             link_max=5.0, match_used=0.9, match_rms=0.4, match_max=1.5, loose_their_frac=0.8, their_sigma=0.3, Q_min=5.0,
             gate_q=2.0, gate_Q=0.5, dup_dt=120.0, dup_sep=2.0, orbit_gate=600.0, same_dt_s=5.0, same_sep=1.0,
             robust_their_frac=0.95, robust_used=0.8, rows_multi_deg=0.5, rows_single_deg=15.0, rows_n=15)
_UNP = {c: k for k, c in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUV")}


def mpc_file(name="Distant.txt", refresh=False, max_age_days=1.0):
    """Path of an MPC bulk orbit file (``MPC_URLS``) in <cache>/known, downloaded again when older than ``max_age_days``
    (new designations and orbits appear with every Daily Orbit Update) or with refresh=True."""
    from . import config
    path = config.cache_dir() / "known" / name
    if refresh or not path.exists() or time.time() - path.stat().st_mtime > max_age_days * 86400:
        b = net.fetch(MPC_URLS[name], timeout=1800)
        if (name.endswith(".gz") and b[:2] != b"\x1f\x8b") or (not name.endswith(".gz") and len(b.split(b"\n", 1)[0]) < 200):
            raise net.ServiceError(f"MPC {name}: unexpected answer " + repr(b[:200]))
        path.parent.mkdir(parents=True, exist_ok=True)
        net.save(path, b)
    return path


def _jd_ymd(y, m, d):
    """Calendar dates (integer arrays) -> JD at 12h."""
    y, m, d = (np.asarray(x, int) for x in (y, m, d))
    t = (np.asarray(y - 1970, "datetime64[Y]").astype("datetime64[M]") + (m - 1)).astype("datetime64[D]") + (d - 1)
    return (t - np.datetime64("1858-11-17")).astype(float) + 2400001.0


def mpc_orbits(paths, Q_min=CHECK["Q_min"]):
    """MPC orbits of MPCORB-format files (Distant.txt, MPCORB.DAT[.gz]) as arrays: name, desig (what get-obs takes),
    packed, src, epoch (JD TT), a e i node peri M (heliocentric ecliptic J2000), U, ref, nobs, nopp, arc, ts (n, 3)
    = first, middle and last date of the observed arc (JD), X = barycentric equatorial states at epoch. Every orbit with
    aphelion Q = a (1 + e) >= ``Q_min`` AU is kept, from every file (no cut by rate of motion: a slow mover's orbit can
    sit in MPCORB); an object in several files is kept once."""
    import gzip
    lines, src, seen = [], [], set()
    for p in paths:
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rb") as f:
            for ln in f:
                if len(ln) < 202 or ln[:1] == b"-" or ln[25:26] != b" " or not ln[20:25].strip() or ln[:7] in seen:
                    continue
                if not (_num(ln[92:103]) * (1 + _num(ln[70:79])) >= Q_min):
                    continue
                seen.add(ln[:7])
                lines.append(ln[:202])
                src.append(str(p).replace("\\", "/").rsplit("/", 1)[-1])
    B = np.array(lines, "S202").view("S1").reshape(-1, 202)
    col = lambda a, b: B[:, a:b].copy().view(f"S{b - a}").ravel()
    num = lambda a, b: np.where(np.char.strip(col(a, b)) == b"", b"nan", col(a, b)).astype(float)
    a, e = num(92, 103), num(70, 79)
    ok = (a > 0) & (e >= 0) & (e < 0.995)
    pe, inv = np.unique(col(20, 25).astype(str), return_inverse=True)        # packed epochs, at 0h TT
    ep = _jd_ymd(*np.array([[100 * _UNP[x[0]] + int(x[1:3]), _UNP[x[3]], _UNP[x[4]]] for x in pe]).T)[inv] - 0.5
    last = _jd_ymd(num(194, 198), num(198, 200), num(200, 202))
    arc = np.char.strip(col(127, 136)).astype(str)
    days = np.char.endswith(arc, "days")                                        # 'nnnn days', else 'yyyy-yyyy'
    n_days = np.where(days, np.char.partition(arc, " ")[:, 0], "nan").astype(float)
    y1 = np.where(days, "nan", np.char.partition(arc, "-")[:, 0]).astype(float)
    first = np.where(days, last - n_days, np.minimum(last, _jd_ymd(np.nan_to_num(y1, nan=2000), 7, 1)))
    name = np.char.strip(col(166, 194)).astype(str)
    out = dict(name=name, desig=np.array([n[1:n.index(")")] if n.startswith("(") else n for n in name]),
               packed=np.char.strip(col(0, 7)).astype(str), src=np.array(src), epoch=ep, a=a, e=e, i=num(59, 68),
               node=num(48, 57), peri=num(37, 46), M=num(26, 35), U=np.char.strip(col(105, 106)).astype(str),
               ref=np.char.strip(col(107, 116)).astype(str), nobs=num(117, 122), nopp=num(123, 126), arc=arc,
               ts=np.c_[first, (first + last) / 2, last])
    out = {k: v[ok] for k, v in out.items()}
    out["X"] = _states(out)
    return out


def _num(b):
    try:
        return float(b)
    except ValueError:
        return np.nan


def _states(m):
    """Barycentric equatorial states (n, 6) at each epoch of heliocentric ecliptic elements (vectorised; the Sun's
    barycentric state from astropy at the distinct epochs)."""
    from astropy.coordinates import get_body_barycentric_posvel
    from astropy.time import Time

    from . import orbit
    i, node, peri, M, a, e = np.radians(m["i"]), np.radians(m["node"]), np.radians(m["peri"]), np.radians(m["M"]), m["a"], m["e"]
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    cO, sO, cw, sw, ci, si = np.cos(node), np.sin(node), np.cos(peri), np.sin(peri), np.cos(i), np.sin(i)
    P = np.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], -1)
    Q = np.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], -1)
    n, den = np.sqrt(orbit.GM_SUN / a ** 3), 1 - e * np.cos(E)
    x = (a * (np.cos(E) - e))[:, None] * P + (a * np.sqrt(1 - e * e) * np.sin(E))[:, None] * Q
    v = (-a * n * np.sin(E) / den)[:, None] * P + (a * n * np.sqrt(1 - e * e) * np.cos(E) / den)[:, None] * Q
    ue, inv = np.unique(m["epoch"], return_inverse=True)
    p, w = get_body_barycentric_posvel("sun", Time(ue, format="jd", scale="tt"))
    return np.c_[x @ orbit.ECL + p.xyz.to("au").value.T[inv], v @ orbit.ECL + w.xyz.to("au/d").value.T[inv]]


def _earth(jd):
    """Barycentric position of the geocentre (..., 3) at JD (TDB) values (any shape)."""
    import warnings

    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    from erfa import ErfaWarning
    jd = np.asarray(jd, float)
    u, inv = np.unique(np.round(jd.ravel(), 6), return_inverse=True)
    with warnings.catch_warnings():                 # first dates of old objects lie before 1900 ("dubious year")
        warnings.simplefilter("ignore", ErfaWarning)
        p = get_body_barycentric("earth", Time(u, format="jd", scale="tdb")).xyz.to("au").value.T
    return p[inv].reshape(jd.shape + (3,))


def _radec_own(X, t0, jd, obs):
    """Geocentric astrometric RA, Dec [deg] (k, m) of k states X, each at its own epoch t0 (k,), at times jd (k, m)."""
    from . import orbit
    lt = 0.0
    for _ in range(3):
        p = orbit.kepler(X[:, :3], X[:, 3:], jd - t0[:, None] - lt) - obs
        d = np.linalg.norm(p, axis=-1)
        lt = d / orbit.C_AU_D
    return np.degrees(np.arctan2(p[..., 1], p[..., 0])) % 360, np.degrees(np.arcsin(p[..., 2] / d))


def _sep_deg(a1, d1, a2, d2):
    a1, d1, a2, d2 = map(np.radians, (a1, d1, a2, d2))
    return np.degrees(np.arccos(np.clip(np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a1 - a2), -1, 1)))


def _pole(x, v):
    h = np.cross(x, v)
    return h / np.linalg.norm(h, axis=-1, keepdims=True)


def screen_epochs(o, S, arc, C, rules=CHECK):
    """The screen. A (the decisive direction): our orbit ``o`` at each catalogue object's first, middle and last arc
    date against its MPC orbit there, chi = separation / (rms of our clones ``S`` + 0.01 deg) < 5 at all three.
    B: its MPC orbit within 0.3 deg of our first, middle and last row. C: orbit poles within 1 deg and A separation
    < 5 deg (coplanar). -> [pair dicts] for A, B or C."""
    from . import orbit
    k = len(C["epoch"])
    if not k:
        return []
    jd = C["ts"] + 69.184 / 86400                                     # UTC-ish dates -> TDB (screening accuracy)
    E = _earth(jd)
    ra0, de0 = orbit.radec(o.x0, o.v0, o.t0, jd.ravel(), E.reshape(-1, 3))
    ra0, de0 = ra0[0].reshape(k, 3), de0[0].reshape(k, 3)
    rt, dt = _radec_own(C["X"], C["epoch"], jd, E)                    # their orbit at their own dates
    sA = _sep_deg(ra0, de0, rt, dt)
    pole = np.degrees(np.arccos(np.clip(_pole(C["X"][:, :3], C["X"][:, 3:]) @ _pole(o.x0, o.v0), -1, 1)))
    near = np.flatnonzero((sA.min(1) < rules["near_deg"]) | (pole < rules["pole_deg"]))
    if not len(near):
        return []
    Sc = S[1:]
    rc, dc = orbit.radec(Sc[:, :3], Sc[:, 3:], o.t0, jd[near].ravel(), E[near].reshape(-1, 3))
    sig = np.sqrt(np.mean(_sep_deg(rc, dc, ra0[near].ravel(), de0[near].ravel()) ** 2, 0)).reshape(-1, 3)
    chi = sA[near] / (sig + rules["sig_floor_deg"])
    o3 = np.argsort(arc.mjd)[[0, len(arc.mjd) // 2, -1]]
    jo = np.broadcast_to(arc.jd[o3], (len(near), 3))
    rb, db = _radec_own(C["X"][near], C["epoch"][near], jo, np.broadcast_to(arc.obs[o3], (len(near), 3, 3)))
    sB = _sep_deg(rb, db, arc.ra[o3], arc.dec[o3])
    out = []
    for j, n in enumerate(near):
        A, B, Cp = chi[j].max() < rules["chi"], sB[j].max() < rules["b_deg"], pole[n] < rules["pole_deg"] and sA[n].min() < rules["near_deg"]
        if A or B or Cp:
            out.append(dict(k=int(n), name=str(C["name"][n]), desig=str(C["desig"][n]), src=str(C["src"][n]), A=bool(A), B=bool(B),
                            C=bool(Cp), chiA=round(float(chi[j].max()), 2), sepA_deg=sA[n].round(4).tolist(),
                            sigA_deg=sig[j].round(4).tolist(), sepB_deg=sB[j].round(4).tolist(), pole_deg=round(float(pole[n]), 3),
                            their=dict(a=float(C["a"][n]), e=float(C["e"][n]), i=float(C["i"][n]), arc=str(C["arc"][n]),
                                       nopp=float(C["nopp"][n]), nobs=float(C["nobs"][n]), U=str(C["U"][n]), ref=str(C["ref"][n]))))
    return out


def screen_rows(o, arc, C, rules=CHECK):
    """Screen B2: EVERY catalogue orbit propagated (two-body) from its own epoch to OUR row epochs, its largest separation
    from our measured positions. screen_epochs tests B only for orbits already near by A (5 deg at their dates) or by
    the pole (1 deg), so a short arc of ours, whose extrapolation to their dates is degrees off, never reaches B (the
    survey's check missed 2015 KJ176, (523643) 2010 TY53, 2014 WB626 and others that way, 23 Nov 2026). Kept: the
    ``rows_n`` nearest multi-opposition orbits within ``rows_multi_deg``, the ``rows_n`` nearest one-opposition orbits
    within ``rows_single_deg`` (a 29-day orbit sits degrees off in two-body years later) and the ``rows_n`` one-opposition
    orbits of that radius closest to our orbit pole (a lost orbit 4.7 deg off, 17th by distance, was 2nd by pole).
    -> [dict(k, name, desig, src, sepB2_deg, pick "multi" | "single" | "pole")]."""
    k = len(C["epoch"])
    if not k:
        return []
    sb = _sep_deg(*_radec_own(C["X"], C["epoch"], np.broadcast_to(arc.jd, (k, len(arc))),
                              np.broadcast_to(arc.obs, (k,) + arc.obs.shape)), arc.ra, arc.dec).max(1)
    single, order = C["nopp"] <= 1, np.argsort(sb)
    pick = {int(j): "multi" for j in order[~single[order] & (sb[order] < rules["rows_multi_deg"])][:rules["rows_n"]]}
    near1 = single & (sb < rules["rows_single_deg"])
    pick |= {int(j): "single" for j in order[near1[order]][:rules["rows_n"]]}
    pole = np.degrees(np.arccos(np.clip(_pole(C["X"][:, :3], C["X"][:, 3:]) @ _pole(o.x0, o.v0), -1, 1)))
    by_pole = np.argsort(pole)
    for j in [int(j) for j in by_pole[near1[by_pole]] if int(j) not in pick][:rules["rows_n"]]:
        pick[j] = "pole"
    return [dict(k=j, name=str(C["name"][j]), desig=str(C["desig"][j]), src=str(C["src"][j]), sepB2_deg=round(float(sb[j]), 4), pick=w)
            for j, w in sorted(pick.items(), key=lambda x: sb[x[0]])]


def _at(X, t0, t):
    """States X (k, 6) at epochs t0 (k,) propagated (two-body) to one time t -> (k, 6)."""
    from . import orbit
    h = 1e-3
    P = orbit.kepler(X[:, :3], X[:, 3:], (t - np.asarray(t0, float))[:, None] + np.array([-h, 0.0, h]))
    return np.c_[P[:, 1], (P[:, 2] - P[:, 0]) / (2 * h)]


def _fit_from(a, starts):
    """Best (by rms) free 6-parameter fit of arc a from several (x0, v0) starts -> (rms ["], per-row residuals ["], x, v)."""
    best = None
    for x0, v0 in starts:
        try:
            p, _ = a.fit6(a.to_p6(np.asarray(x0), np.asarray(v0)))
        except (ValueError, FloatingPointError):
            continue
        x, v = a.from_p6(p)
        r = a.residuals(x, v) * np.r_[a.sigma, a.sigma]
        rr = np.hypot(r[:len(a)], r[len(a):])
        rms = float(np.sqrt(np.mean(rr ** 2)))
        if np.isfinite(rms) and (best is None or rms < best[0]):
            best = (rms, rr, x, v)
    return best


def link(arc, o, S, C, k, rules=CHECK):
    """Local linkage pre-test (no download): our rows plus 5 positions of the MPC orbit inside its own arc, one free
    two-body fit from our orbit, ``link_starts`` clones and their orbit moved to our epoch. Linkable: rms < 2" and every
    row < 5". -> dict(rms, max, ours_max, theirs_max, linkable, x, v)."""
    ts = np.linspace(C["ts"][k, 0], C["ts"][k, 2], 5)
    jd = ts + 69.184 / 86400
    r, d = _radec_own(C["X"][k:k + 1], C["epoch"][k:k + 1], jd[None], _earth(jd)[None])
    a = arc.extend(ts - 2400000.5, r[0], d[0], sigma=float(np.median(arc.sigma)), site="500")
    th = _at(C["X"][k:k + 1], C["epoch"][k:k + 1], arc.t0)[0]
    best = _fit_from(a, [(o.x0, o.v0)] + [(s[:3], s[3:]) for s in S[1:1 + rules["link_starts"]]] + [(th[:3], th[3:])])
    if best is None:
        return dict(rms=None, linkable=False)
    rms, rr, x, v = best
    n = len(arc)
    return dict(rms=round(rms, 3), max=round(float(rr.max()), 2), ours_max=round(float(rr[:n].max()), 2),
                theirs_max=round(float(rr[n:].max()), 2), linkable=bool(rms < rules["link_rms"] and rr.max() < rules["link_max"]), x=x, v=v)


def get_obs(desig, refresh=False):
    """Published astrometry of a designated object (MPC get-obs, ADES_DF rows), cached in <cache>/known/getobs. Only the
    designation is sent."""
    from . import config
    path = config.cache_dir() / "known" / "getobs" / (desig.replace(" ", "_").replace("/", "_") + ".json")
    if refresh or not path.exists():
        b = net.fetch(GET_OBS, json.dumps({"desigs": [desig], "output_format": ["ADES_DF"]}).encode(),
                      {"Content-Type": "application/json"}, timeout=300, method="GET")
        try:
            rows = json.loads(b)[0]["ADES_DF"]
        except (ValueError, LookupError, TypeError):
            raise net.ServiceError(f"MPC get-obs {desig}: unexpected answer " + repr(b[:200])) from None
        path.parent.mkdir(parents=True, exist_ok=True)
        net.save(path, json.dumps(rows))
    return json.loads(path.read_text())


def their_rows(rows, sigma=CHECK["their_sigma"]):
    """Optical positions of ADES_DF rows from fixed ground stations -> dicts mjd, ra, dec, sig, stn (rmsRA/rmsDec as
    in ades.read). Roving and space-based stations (no fixed position in the MPC list) are left out."""
    from astropy.time import Time

    from . import orbit
    out = []
    for r in rows:
        if r.get("Obstype", "optical") != "optical" or r.get("mode") in ("RAD", "OCC") or not r.get("ra") or not r.get("dec"):
            continue
        try:
            lon, rc, rs = orbit.site_constants(r["stn"])
        except ValueError:
            continue
        if rc == rs == 0 and r["stn"] != "500":
            continue
        s = max(float(r.get("rmsra") or sigma), float(r.get("rmsdec") or sigma))
        out.append(dict(mjd=float(Time(r["obstime"].rstrip("Z").replace(" ", "T"), scale="utc").mjd), ra=float(r["ra"]), dec=float(r["dec"]),
                        sig=s, rmsRA=s, rmsDec=s, stn=r["stn"], astCat=r.get("astcat") or "UNK"))
    return sorted(out, key=lambda x: x["mjd"])


def same_exposure(arc, T, rules=CHECK):
    """Published rows ``T`` (``their_rows``) that are OUR detections of the same exposure: same station, mid-times within
    ``same_dt_s`` and positions within ``same_sep`` arcsec of one of our rows. -> (the other published rows, [(k, our index,
    sep)] of the dropped ones). Such a pair is ONE observation: our row is kept (it is the row under test, measured on the
    image), the published one is dropped, and every "rows used" rule of ``joint`` (>= 90 % match, < 80 % seeding) is
    applied to the merged set. Given both, Find_Orb sets the two observations at the same second aside and a true identity
    fails the 90 % rule (2016 GR397, 22 Nov 2026: 28/46 used)."""
    keep, shared = [], []
    for k, t in enumerate(T):
        m = np.flatnonzero((arc.site == t["stn"]) & (np.abs(arc.mjd - t["mjd"]) * 86400 <= rules["same_dt_s"]))
        sp = [_sep(arc.ra[j], arc.dec[j], t["ra"], t["dec"]) for j in m]
        j = int(np.argmin(sp)) if sp else None
        if j is not None and sp[j] <= rules["same_sep"]:
            shared.append((k, int(m[j]), round(float(sp[j]), 3)))
        else:
            keep.append(t)
    return keep, shared


def joint(arc, o, rows, start=None, backend="internal", our_obs=None, rules=CHECK):
    """The decisive test with their published rows: residuals of THEIR rows from OUR orbit alone (``theirs_from_ours``),
    then one joint fit of both sets (internal two-body from our orbit and ``start``; or Find_Orb with ``our_obs``, the
    ades.read rows of our arc). The fit must use >= 90% of the rows, with 0 < rms < 0.4" (a zero rms is a degenerate fit)
    and every one of OUR rows < 1.5"; then 'strict': every one of THEIR rows < 1.5" too, or 'loose': >= 80% of theirs
    < 1.5" (old discordant published rows). Either is a match. -> dict(match, rule "strict" | "loose" | None, ...)."""
    from . import orbit
    T = their_rows(rows, rules["their_sigma"])
    if not T:
        return dict(match=False, why="no optical rows from fixed stations")
    T, shared = same_exposure(arc, T, rules)
    if not T:                       # every published row is one of our own detections (same exposure, <= same_sep): the same object
        return dict(match=True, rule="same_exposure", n_shared=len(shared), shared_sep_max=max(x[2] for x in shared), used=0, count=0)
    mj, ra, de, sg, st = (np.array([t[k] for t in T]) for k in ("mjd", "ra", "dec", "sig", "stn"))
    at = orbit.Arc(mj, ra, de, sg, st.astype(object), ref=arc.ref)
    r = at.residuals(o.x0, o.v0) * np.r_[at.sigma, at.sigma]
    fo = np.hypot(r[:len(at)], r[len(at):])
    out = dict(n_theirs=len(T), n_shared=len(shared), shared_sep_max=max((x[2] for x in shared), default=None),
               stations=sorted(set(st.tolist())), their_arc_mjd=[float(mj.min()), float(mj.max())],
               theirs_from_ours=dict(median=round(float(np.median(fo)), 3), max=round(float(fo.max()), 3)))
    n = len(arc)
    if backend == "findorb":
        from .external import findorb_fit
        obs = [dict(q, mine=True) for q in our_obs] + [dict(t, mine=False) for t in T]
        obs.sort(key=lambda q: q["mjd"])
        res = findorb_fit(obs, float(np.median(arc.sigma)), "W84", o.t0)
        if res is None or res[1]["findorb"]["n_used"] < 0.8 * len(obs):
            # no fit, or one keeping < 80 % of the rows (a possible false minimum, audit 21 Nov c6): again from our orbit
            seed = [o.t0] + list(orbit.convert(o.state, o.t0, orbit.ECLIPTIC, orbit.HELIOCENTRIC))
            res2 = findorb_fit(obs, float(np.median(arc.sigma)), "W84", o.t0, seed=seed)
            if res2 is not None and (res is None or res2[1]["findorb"]["n_used"] > res[1]["findorb"]["n_used"]):
                res = res2
                out["seeded"] = True
        if res is None:
            return dict(out, match=False, why="Find_Orb found no orbit")
        fit, info = res
        rr, mine = np.hypot(*fit.residuals.T), np.array([q["mine"] for q in obs])
        used, count = info["findorb"]["n_used"], len(obs)
        use = np.ones(count, bool)
        use[info["findorb"]["rejected"]] = False
        rms = float(np.sqrt(np.mean(rr[use] ** 2)))
        ours, theirs = rr[mine], rr[~mine]
        out["findorb"] = info["findorb"]
        out["backend"] = backend
        return _decide(out, used, count, rms, ours, theirs, rules, use[mine], use[~mine])
    else:
        a = arc.extend(mj, ra, de, sigma=sg, site=st.astype(object))
        best = _fit_from(a, [(o.x0, o.v0)] + ([start] if start is not None else []))
        if best is None:
            return dict(out, match=False, why="no joint fit")
        rms, rr = best[0], best[1]
        used = count = len(a)
        ours, theirs = rr[:n], rr[n:]
        out["elements"] = orbit.elements(best[2], best[3])
    out["backend"] = backend
    return _decide(out, used, count, rms, ours, theirs, rules)


def _decide(out, used, count, rms, ours, theirs, rules=CHECK, ours_used=None, theirs_used=None):
    """The match rule of ``joint`` on one fit (residuals ["] of our rows and of theirs; which rows the fit kept, None: all)
    -> ``out`` updated. Besides 'strict' and 'loose' (>= 90 % of the rows used), 'robust': rms < 0.4", every one of OUR rows
    used and < 1.5", >= 95 % of THEIR rows < 1.5", >= 80 % of all rows and >= 80 % of theirs used (Find_Orb sets old
    photographic rows aside: 1993 FW 147/183; one of the 565 rows of (523643) 2010 TY53 at 2.6"; survey, 23 Nov 2026)."""
    out.update(used=int(used), count=int(count), rms=round(rms, 3), ours_max=round(float(ours.max()), 3),
               theirs_max=round(float(theirs.max()), 3), theirs_frac=round(float(np.mean(theirs < rules["match_max"])), 3))
    fit_ok = used >= rules["match_used"] * count and round(rms, 3) > 0 and rms < rules["match_rms"] and ours.max() < rules["match_max"]
    strict = fit_ok and theirs.max() < rules["match_max"]
    loose = fit_ok and np.mean(theirs < rules["match_max"]) >= rules["loose_their_frac"]
    ou = np.ones(len(ours), bool) if ours_used is None else np.asarray(ours_used, bool)
    tu = np.ones(len(theirs), bool) if theirs_used is None else np.asarray(theirs_used, bool)
    robust = bool(ou.all() and round(rms, 3) > 0 and rms < rules["match_rms"] and ours.max() < rules["match_max"]
                  and np.mean(theirs < rules["match_max"]) >= rules["robust_their_frac"] and used >= rules["robust_used"] * count
                  and tu.mean() >= rules["robust_used"])
    out.update(match=bool(strict or loose or robust), rule="strict" if strict else "loose" if loose else "robust" if robust else None)
    if round(rms, 3) == 0:
        out["why"] = "zero rms: a degenerate fit, not a pass"
    return out


def check(arc, C, o=None, obs_of=get_obs, backend="internal", our_obs=None, rules=CHECK, r_min=15.0, r_max=200.0, log=print):
    """The known-object check of one object (orbit.Arc ``arc``, best its whole arc) against the MPC orbits ``C``
    (``mpc_orbits``), first cut to the orbits with q <= 2 r and Q >= r / 2 at our distance r: ``screen_epochs`` and
    ``screen_rows`` (their union) -> ``link`` (local, a reported number) -> ``joint`` with ``obs_of(desig)`` (MPC get-obs)
    for every pair with screen A or B whatever ``link`` says (a two-body link fails on long arcs that a perturbed fit
    joins), for screen-B2 pairs with Find_Orb (with the internal two-body fit only if they link), and for C-only pairs that
    link. A joint fit that gives no orbit is undecided, never 'no match'; so is a check that ran no joint fit at all.
    -> dict(status "checked" | "undecided", n_orbits, gated, screened, fits_run, fits_converged, matches, undecided, pairs)
    with the pairs sorted matches first, then by link rms."""
    from . import orbit
    o = o or orbit.fit(arc, r_min, r_max)
    if o is None:
        return dict(status="no_orbit", matches=[], pairs=[])
    S = orbit.sample(arc, o, rules["clones"] + 1)
    r = float(np.linalg.norm(o.x0))
    g = np.flatnonzero((C["a"] * (1 - C["e"]) <= rules["gate_q"] * r) & (C["a"] * (1 + C["e"]) >= rules["gate_Q"] * r))
    Cg = {key: v[g] for key, v in C.items()}
    P = screen_epochs(o, S, arc, Cg, rules)
    B2 = {p["k"]: p for p in screen_rows(o, arc, Cg, rules)}
    for p in P:
        q = B2.pop(p["k"], None)
        p["B2"], p["sepB2_deg"] = q is not None, q and q["sepB2_deg"]
    P += [dict(q, A=False, B=False, C=False, B2=True) for q in B2.values()]
    for p in P:
        p["k"] = int(g[p["k"]])
    log(f"  {len(C['epoch'])} MPC orbits; screen at their own dates: {len(P) - len(B2)} pairs (A {sum(p['A'] for p in P)}, "
        f"B {sum(p['B'] for p in P)}, C {sum(p['C'] for p in P)}); at our rows (B2): {sum(p['B2'] for p in P)}, {len(B2)} more")
    for p in P:
        L = link(arc, o, S, C, p["k"], rules)
        x, v = L.pop("x", None), L.pop("v", None)
        p["link"] = L
        if p["A"] or p["B"] or L["linkable"] or (p["B2"] and backend == "findorb"):
            p["joint"] = joint(arc, o, obs_of(p["desig"]), None if x is None else (x, v), backend, our_obs, rules)
            p["undecided"] = "used" not in p["joint"] and "rule" not in p["joint"]      # no fit: not a 'no match'
        p["match"] = bool(p.get("joint", {}).get("match"))
        log(f"  {p['name']}: link rms {L['rms']}\"" + (f", joint {p['joint'].get('used')}/{p['joint'].get('count')} rms "
                                                      f"{p['joint'].get('rms')}\" -> {'MATCH' if p['match'] else 'UNDECIDED' if p['undecided'] else 'no match'}" if "joint" in p else ""))
    P.sort(key=lambda p: (not p["match"], p["link"]["rms"] if p["link"]["rms"] is not None else 1e9))
    run = sum("joint" in p for p in P)
    und = [p["desig"] for p in P if p.get("undecided")]
    matches = [p["desig"] for p in P if p["match"]]
    return dict(status="checked" if matches or (run and not und) else "undecided", n_orbits=int(len(C["epoch"])), gated=int(len(g)),
                screened=len(P), fits_run=run, fits_converged=run - len(und), matches=matches, undecided=und, pairs=P)


# ---------------------------------------------------------------- registry / duplicate check (local only)
def registry_tracks(paths):
    """ADES PSV files or folders (every *.psv below) -> {track: rows} (``ades.read``: trkSub, else provID, else permID;
    a track in several files is merged)."""
    from pathlib import Path

    from . import ades
    out = {}
    for p in map(Path, paths):
        for f in sorted(p.rglob("*.psv")) if p.is_dir() else [p]:
            for t, rows in ades.read(f).items():
                out.setdefault(t, []).extend(rows)
    return {t: sorted(v, key=lambda r: r["mjd"]) for t, v in out.items()}


def _rarc(rows, rules):
    """orbit.Arc of rows as confirm keeps them (mid, sig, site) or as ades.read gives them (mjd, rmsRA/rmsDec, stn)."""
    from . import orbit
    rows = sorted(rows, key=lambda r: r.get("mid", r.get("mjd")))
    sig = [r.get("sig") or max(r.get("rmsRA") or 0, r.get("rmsDec") or 0) or rules["their_sigma"] for r in rows]
    return orbit.Arc([r.get("mid", r.get("mjd")) for r in rows], [r["ra"] for r in rows], [r["dec"] for r in rows], sig,
                     [r.get("site") or r.get("stn") or "W84" for r in rows])


def _offsets(o, a, idx=None):
    """Offsets ["] of orbit o (two-body) from the rows ``idx`` of arc a (all rows if None)."""
    from . import orbit
    if idx is not None:
        a = orbit.Arc(a.mjd[idx], a.ra[idx], a.dec[idx], a.sigma[idx], a.site[idx])
    s = _at(np.r_[o.x0, o.v0][None], [o.t0], a.t0)[0]
    r = a.residuals(s[:3], s[3:]) * np.r_[a.sigma, a.sigma]
    return np.hypot(r[:len(a)], r[len(a):])


_TRACK_ORBITS = {}


def _track_orbit(t, b, r_min, r_max):
    """A registry track's own orbit, fitted once per process (the same rows give the same fit; 384 fits took ~600 s of
    every confirm run)."""
    from . import orbit
    k = (t, r_min, r_max, b.mjd.tobytes(), b.ra.tobytes(), b.dec.tobytes(), np.asarray(b.sigma).tobytes(), tuple(np.atleast_1d(b.site).tolist()))
    if k not in _TRACK_ORBITS:
        _TRACK_ORBITS[k] = orbit.fit(b, r_min, r_max)
    return _TRACK_ORBITS[k]


def registry_check(rows, orbit_, registry, rule=None, log=print):
    """Is this object already in the registry (the user's registered objects and other candidates)? All local.
    rows: our rows (dicts mid|mjd, ra, dec, sig|rmsRA, site|stn); orbit_: our orbit.Orbit (None: fitted here);
    registry: {track: rows} or ADES PSV paths (``registry_tracks``). (a) row duplicates: a registry row within ``dup_dt``
    s and ``dup_sep``"; (b) each track's own orbit (fitted from its rows) at our first, middle and last row; (c) our orbit
    at the first, middle and last row of each track (covers tracks with no or a bad fit). A track closer than
    ``orbit_gate``" at all three rows in (b) or (c) gets a two-body joint fit of both row sets with the match rule of
    ``joint`` (strict or loose). -> dict(status "checked", duplicates [track], row_duplicates, pairs)."""
    from . import orbit
    R = dict(CHECK, **(rule or {}))
    if not isinstance(registry, dict):
        registry = registry_tracks(registry)
    a = _rarc(rows, R)
    o = orbit_ or orbit.fit(a, R.get("r_min", 15.0), R.get("r_max", 200.0))
    three = lambda n: [0, n // 2, n - 1]
    dups, pairs = [], []
    for t, rr in registry.items():
        b = _rarc(rr, R)
        dt = np.abs(a.mjd[:, None] - b.mjd[None]) * 86400 < R["dup_dt"]
        i, j = np.nonzero(dt)
        same = [(int(x), int(y)) for x, y in zip(i, j) if _sep(a.ra[x], a.dec[x], b.ra[y], b.dec[y]) < R["dup_sep"]]
        if same:
            dups.append(dict(track=t, rows=[(float(a.mjd[x]), float(b.mjd[y])) for x, y in same]))
        ob = _track_orbit(t, b, R.get("r_min", 15.0), R.get("r_max", 200.0)) if len(b) >= 3 else None
        fwd = float(_offsets(ob, a, three(len(a))).max()) if ob is not None else None
        rev = float(_offsets(o, b, three(len(b))).max()) if o is not None else None
        if not (min(x for x in (fwd, rev, np.inf) if x is not None) < R["orbit_gate"]):
            continue
        ab = a.extend(b.mjd, b.ra, b.dec, sigma=b.sigma, site=b.site)
        starts = [(lambda s: (s[:3], s[3:]))(_at(np.r_[q.x0, q.v0][None], [q.t0], ab.t0)[0]) for q in (o, ob) if q is not None]
        best = _fit_from(ab, starts)
        p = dict(track=t, fwd_max=None if fwd is None else round(fwd, 1), rev_max=None if rev is None else round(rev, 1))
        if best is None:
            p.update(match=False, why="no joint fit")
        else:
            _decide(p, len(ab), len(ab), best[0], best[1][:len(a)], best[1][len(a):], R)
        pairs.append(p)
        log(f"  registry {t}: (b) {p['fwd_max']}\" (c) {p['rev_max']}\" -> joint {p.get('rms')}\" {'DUPLICATE' if p['match'] else 'no match'}")
    names = [d["track"] for d in dups] + [p["track"] for p in pairs if p["match"]]
    return dict(status="checked", n_tracks=len(registry), duplicates=list(dict.fromkeys(names)), row_duplicates=dups, pairs=pairs)


def batch_check(tracks, rule=None, log=print):
    """(d) inside a batch: every track against every other one, both ways ({track: rows} -> {track: registry_check})."""
    return {t: registry_check(rr, None, {u: v for u, v in tracks.items() if u != t}, rule, log) for t, rr in tracks.items()}
