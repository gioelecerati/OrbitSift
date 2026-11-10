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
