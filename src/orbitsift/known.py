"""Known objects: small-body identification (JPL sb_ident, or IMCCE SkyBoT) and JPL Horizons ephemerides.

Always check survivors against known objects with a *wide* search: objects with poor orbits can be
degrees away from their nominal prediction after a decade.
"""
import json
import urllib.parse

import numpy as np

from . import net

SB_IDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
SKYBOT = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"


def _sexa(x):
    sg = "-" if x < 0 else ""
    d = abs(x)
    m = (d % 1) * 60
    s = (m % 1) * 60
    return f"{sg}{int(d):02d}-{int(m):02d}-{s:04.1f}"


def identify(ra, dec, mjd_utc, site="W84", half_width=0.05, max_dist=300.0, backend="jpl", two_pass=False):
    """Known small bodies near (ra, dec) [deg] at a UTC MJD seen from an MPC site.

    half_width: half size of the search box [deg]; max_dist: keep objects within this many arcsec.
    Returns [(name, distance from centre ["], V)], nearest first. backend 'jpl': the two-body first pass
    of sb_ident (~1' accuracy for a TNO a decade from its orbit epoch; can take minutes per field);
    'skybot': IMCCE SkyBoT cone search of radius half_width x sqrt(2) (seconds; same kind of answer).
    two_pass (jpl): sb_ident's second pass, a numerical integration of every object beyond 5.5 AU to the epoch (exact to
    ~0.1" where the first pass can be off by arcminutes; slower)."""
    if backend == "skybot":
        return _skybot(ra, dec, mjd_utc, site, half_width * 2 ** 0.5, max_dist)
    if backend != "jpl":
        raise ValueError(f"unknown identify backend {backend!r}")
    q = urllib.parse.urlencode({"mpc-code": site, "obs-time": f"{mjd_utc + 2400000.5:.5f}",
                                "fov-ra-center": _sexa(ra / 15), "fov-dec-center": _sexa(dec),
                                "fov-ra-hwidth": half_width, "fov-dec-hwidth": half_width,
                                **({"two-pass": "true", "suppress-first-pass": "true", "mag-required": "false",
                                    "sb-cdata": json.dumps({"AND": ["a|GT|5.5"]})} if two_pass else {})})
    r = json.loads(net.fetch(f"{SB_IDENT}?{q}", timeout=600))
    k = "second" if two_pass else "first"
    f = r.get(f"fields_{k}", [])
    rows = [dict(zip(f, x)) for x in r.get(f"data_{k}_pass", [])]
    key = 'Dist. from center Norm (")'
    out = [(x["Object name"].strip(), float(x[key]), x.get("Visual magnitude (V)")) for x in rows if float(x[key]) < max_dist]
    return sorted(out, key=lambda x: x[1])


def _skybot(ra, dec, mjd_utc, site, radius, max_dist):
    q = urllib.parse.urlencode({"-ep": f"{mjd_utc + 2400000.5:.6f}", "-ra": f"{ra:.7f}", "-dec": f"{dec:.7f}",
                                "-rd": f"{radius:.5f}", "-mime": "text", "-output": "basic", "-loc": site, "-filter": "0",
                                "-objFilter": "111", "-refsys": "EQJ2000", "-from": "orbitsift"})
    out = []
    for line in net.fetch(f"{SKYBOT}?{q}", timeout=300).decode(errors="replace").splitlines():
        c = [x.strip() for x in line.split("|")]
        if line.startswith("#") or len(c) < 8:
            continue                                   # Num | Name | RA | DE | Class | Mv | Err | d(arcsec) | ...
        name = c[1] if c[0] in ("-", "") else f"{c[0]} ({c[1]})"
        d = float(c[7])
        if d < max_dist:
            out.append((name, d, c[5]))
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
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(fields=r["fields"], data=r["data"])))
        tmp.replace(path)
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


def forward(states, t0, mjd_utc, site="500", backend="jpl"):
    """Forward check: predict the nominal orbit and clones (``states`` at t0, as in ``screen``) to a recent date
    ``mjd_utc`` and list the known objects inside the clones' 99% extent + 70" (sb_ident second pass, or SkyBoT).
    -> dict(ra, dec, ext99_arcsec, half_width_deg, known=[(name, distance ["], V)])."""
    from . import orbit
    ra, dec = orbit.predict(np.atleast_2d(states), t0, np.array([mjd_utc]), site)
    ra, dec = ra[:, 0], dec[:, 0]
    sep = np.hypot(((ra - ra[0] + 180) % 360 - 180) * np.cos(np.radians(dec[0])), dec - dec[0]) * 3600
    ext = float(np.percentile(sep, 99)) if len(sep) > 1 else 0.0
    hw = min(1.5, max(0.05, (ext + 70) / 3600))
    k = identify(float(ra[0]), float(dec[0]), mjd_utc, site, half_width=hw, max_dist=ext + 70, backend=backend, two_pass=True)
    return dict(ra=float(ra[0]), dec=float(dec[0]), ext99_arcsec=ext, half_width_deg=hw, known=k)
