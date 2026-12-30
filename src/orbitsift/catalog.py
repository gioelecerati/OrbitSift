"""NOIRLab Source Catalog DR2 (NSC DR2) through the Astro Data Lab TAP service (anonymous access).

NSC DR2 merges every public DECam (and Mosaic3 / 90Prime) exposure up to late 2019 into objects. A
slow mover leaves one *single-night* object per night (all its measurements within ``maxdt`` days);
those "orphans" are the input of the linker. Queries are cached on disk as gzipped CSV, so a tile is
downloaded once.
"""
import csv
import gzip
import io
import os
import urllib.parse
import warnings
from functools import lru_cache

import numpy as np

from . import config, net

TAP_URL = "https://datalab.noirlab.edu/tap/sync"
# V minus band for a solar-colour reflector (Willmer 2018 solar colours, Jester+2005 V transformation)
VCOL = {"g": -0.27, "r": 0.17, "i": 0.28, "z": 0.31, "Y": 0.31, "VR": 0.1, "u": -1.2}
MAG_COLUMNS = {"g": "gmag", "r": "rmag", "i": "imag", "z": "zmag", "Y": "ymag", "VR": "vrmag"}
STATIONS = {"c4d": "W84", "k4m": "695", "ksb": "V00"}    # NSC instruments: DECam, Mosaic3, 90Prime


def night(mjd):
    """Integer night label (CTIO nights run ~23-10 UT)."""
    return np.floor(np.asarray(mjd) - 0.5).astype(int)


def tap(query, timeout=None):
    """Run an ADQL query, return rows as dicts of strings."""
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    txt = net.fetch(TAP_URL, data, timeout=timeout).decode()
    if txt.lstrip().startswith("<"):
        raise net.ServiceError("TAP error: " + txt[:600])
    return list(csv.DictReader(io.StringIO(txt)))


def cache_path(name):
    """Where ``cached(name, ...)`` keeps its rows."""
    return config.cache_dir() / "nsc" / f"{name}.csv.gz"


def cached(name, query):
    """``tap(query)`` cached as <cache>/nsc/<name>.csv.gz (written atomically)."""
    path = cache_path(name)
    if path.exists():
        with gzip.open(path, "rt") as f:
            return list(csv.DictReader(f))
    rows = tap(query)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    return rows


@lru_cache(maxsize=32)
def _tile_rows(name, select, where, ra0, dec0):
    rows = cached(f"{name}_{ra0:03d}{dec0:+03d}", f"{select} WHERE 't' = Q3C_RADIAL_QUERY(ra, dec, {ra0 + 0.5}, {dec0 + 0.5}, 0.75) AND "
                  f"ra >= {ra0} AND ra < {ra0 + 1} AND dec >= {dec0} AND dec < {dec0 + 1}{where}")
    return rows, np.array([float(r["ra"]) for r in rows]), np.array([float(r["dec"]) for r in rows])


def near(name, select, ra, dec, h, where=""):
    """Rows of ``select`` (ADQL 'SELECT ... FROM table' with ra, dec columns; ``where``: ' AND ...' extra cuts) in
    the box |dRA| <= h / cos(dec), |dDec| <= h around (ra, dec). Fetched once per 1 deg tile cell (cached as
    <name>_<tile id>) and cut here: the query names the tile, never (ra, dec)."""
    from .tiles import tiles_in
    hr = h / np.cos(np.radians(min(89.0, abs(dec) + h)))     # ponytail: tiles_in walks RA cells, slow near the poles
    out = []
    for t in {t["id"]: t for t in tiles_in(ra - hr, ra + hr, max(-90.0, dec - h), min(90.0, dec + h))}.values():
        rows, a, d = _tile_rows(name, select, where, t["ra0"], t["dec0"])
        k = np.flatnonzero((np.abs((a - ra + 180) % 360 - 180) <= h / np.cos(np.radians(dec))) & (np.abs(d - dec) <= h))
        out += [rows[i] for i in k]
    return out


def _box_where(ra0, ra1, dec0, dec1, prefix=""):
    """WHERE clause for an RA/Dec box; RA may run below 0 or above 360 (wrap)."""
    c = f"{prefix}ra"
    if ra0 < 0:
        r = f"({c} >= {ra0 + 360} OR {c} <= {ra1})"
    elif ra1 > 360:
        r = f"({c} >= {ra0} OR {c} <= {ra1 - 360})"
    else:
        r = f"{c} BETWEEN {ra0} AND {ra1}"
    return f"{r} AND {prefix}dec BETWEEN {dec0} AND {dec1}"


def _tag(box):
    return "_".join(f"{x:.3f}" for x in box)


def orphans_name(box, maxdt=0.6):
    """Cache name of ``orphans(box, maxdt)``."""
    return f"orphans_{_tag(box)}_{maxdt:g}"


def orphans(box, maxdt=0.6):
    """NSC DR2 objects in box (ra0, ra1, dec0, dec1) seen on one night only (deltamjd < maxdt), with
    Gaia DR3 and Legacy Survey DR10 counterpart ids (1.5" crossmatch) for the static-source veto."""
    q = ("SELECT o.id, o.ra, o.dec, o.mjd, o.deltamjd, o.ndet, o.gmag, o.rmag, o.imag, o.zmag, o.ymag, o.vrmag, "
         "o.class_star, o.fwhm, o.flags, g.id2 AS gaia, l.id2 AS ls FROM nsc_dr2.object AS o "
         "LEFT JOIN nsc_dr2.x1p5__object__gaia_dr3__gaia_source AS g ON o.id = g.id1 "
         "LEFT JOIN nsc_dr2.x1p5__object__ls_dr10__tractor AS l ON o.id = l.id1 "
         f"WHERE {_box_where(*box, 'o.')} AND o.deltamjd < {maxdt}")
    return cached(orphans_name(box, maxdt), q)


ORPHAN_FLOATS = ("ra", "dec", "mjd", "deltamjd", "ndet", "gmag", "rmag", "imag", "zmag", "ymag", "vrmag", "class_star",
                 "fwhm", "flags")


def orphan_arrays(box, maxdt=0.6):
    """``orphans`` as columns: dict(id (str array), static (bool: Gaia or Legacy Survey counterpart), and
    the ORPHAN_FLOATS as float64, nan where empty), in row order. The parsed columns are kept as an .npz
    next to the cached CSV (re-made if the CSV changes), so a tile is parsed once."""
    name = orphans_name(box, maxdt)
    path = cache_path(name)
    if not path.exists():
        orphans(box, maxdt)
    st = path.stat()
    stamp = np.array([st.st_size, st.st_mtime_ns], np.int64)
    npz = path.with_name(f"{name}.npz")
    if npz.exists():
        with np.load(npz) as z:
            if np.array_equal(z["stamp"], stamp):
                return {k: z[k] for k in z.files if k != "stamp"}
    out = _parse_orphans(path)
    tmp = npz.with_suffix(f".{os.getpid()}.tmp.npz")
    try:                                            # best effort: the CSV stays the reference
        np.savez(tmp, stamp=stamp, **out)
        os.replace(tmp, npz)
    except OSError:
        pass
    return out


def _parse_orphans(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    head, _, body = data.partition(b"\n")
    head = next(csv.reader([head.decode()]), [])
    ix = {k: n for n, k in enumerate(head)}
    from . import _native
    r = _native.lib and _native.lib.csv_columns(body, ix["id"], [ix["gaia"], ix["ls"]], [ix[k] for k in ORPHAN_FLOATS])
    if r:
        ids, static, num = r
        return dict(id=np.array(ids, str), static=static, **{k: num[:, j].copy() for j, k in enumerate(ORPHAN_FLOATS)})
    n = len(head)
    rows = [r if len(r) == n else (r + [""] * n)[:n] for r in csv.reader(io.StringIO(body.decode(), newline="")) if r]
    cols = list(zip(*rows)) if rows else [()] * n                    # as DictReader: blank rows skipped
    num = lambda k: np.array([float(x) if x else np.nan for x in cols[ix[k]]], float)
    return dict(id=np.array(cols[ix["id"]] if rows else [], str),
                static=np.array([bool(a or b) for a, b in zip(cols[ix["gaia"]], cols[ix["ls"]])], bool) if rows
                else np.zeros(0, bool), **{k: num(k) for k in ORPHAN_FLOATS})


def _exposure_box(box, margin):
    ra0, ra1, dec0, dec1 = box
    dm = margin / np.cos(np.radians(min(89.0, max(abs(dec0), abs(dec1)) + margin)))
    b = (ra0 - dm, ra1 + dm, max(-90.0, dec0 - margin), min(90.0, dec1 + margin))
    return (0.0, 360.0, b[2], b[3]) if b[1] - b[0] >= 360 else b


def row_exposure(O, ex, win=0.003):
    """The one exposure (index into ``ex``, -1: none within ``win`` d) of each NSC object row. An object's mjd is the
    start of its exposure, or the mean of the starts when it was measured more than once: the nearest exposure in
    time, those in whose band the row has a magnitude first. The row's mid time is O["mjd"] + exptime / 2."""
    t, n = np.asarray(O["mjd"], float), len(ex["mjd"])
    best, cost = np.full(len(t), -1), np.full(len(t), np.inf)
    o = np.argsort(ex["mjd"], kind="stable")
    s = ex["mjd"][o]
    lo, hi = np.searchsorted(s, t - win), np.searchsorted(s, t + win, "right")
    mags = np.array([np.asarray(O[c], float) for c in MAG_COLUMNS.values()])
    row = np.array([list(MAG_COLUMNS).index(b) if b in MAG_COLUMNS else -1 for b in ex["filt"].tolist()], int)
    for m in range(int((hi - lo).max()) if n and len(t) else 0):
        i = np.flatnonzero(lo + m < hi)
        e = o[lo[i] + m]
        c = np.abs(ex["mjd"][e] - t[i]) + np.where((row[e] >= 0) & np.isfinite(mags[row[e], i]), 0.0, 1.0)
        b = c < cost[i]
        best[i[b]], cost[i[b]] = e[b], c[b]
    return best


def exposures_name(box, margin=1.6):
    """Cache name of ``exposures(box, margin)``."""
    return f"exposures_{_tag(_exposure_box(box, margin))}"


def exposures(box, margin=1.6):
    """NSC DR2 DECam exposures whose centre lies within ``margin`` deg of box -> dict of arrays
    (name, mjd = start UTC, ra, dec, filt, exptime, depth = 95% completeness mag, fwhm ["], nmeas)."""
    b = _exposure_box(box, margin)
    q = ("SELECT exposure, mjd, ra, dec, filter, exptime, depth95, fwhm, nmeas FROM nsc_dr2.exposure "
         f"WHERE instrument = 'c4d' AND {_box_where(*b)}")
    rows = cached(exposures_name(box, margin), q)
    g = lambda k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
    return dict(name=np.array([r["exposure"] for r in rows]), mjd=g("mjd"), ra=g("ra"), dec=g("dec"),
                filt=np.array([r["filter"] for r in rows]), exptime=g("exptime"), depth=g("depth95"),
                fwhm=g("fwhm"), nmeas=g("nmeas"))


def vlimit(ex):
    """Per-exposure limiting magnitude converted to V for a solar-colour object."""
    return ex["depth"] + np.array([VCOL.get(f, 0.0) for f in ex["filt"]])


MAX_DENSITY = 30000      # detections per deg^2 after the cuts: denser tiles (Galactic plane, bulge) are not linked


def block_orphans(centre, block, max_density=MAX_DENSITY, left_out=None):
    """Single-night rows of the tiles in ``block`` (from tiles.block), merged with each id once. A tile with more
    than max_density detections per deg^2 (after the cuts) is left out (its id appended to ``left_out``); if it is
    the centre, nothing is returned."""
    from .tiles import area
    rows, seen = [], set()
    for t in block:
        rr = orphans(t["box"])
        if len(detections(rr)["ra"]) / area(t["box"]) > max_density:
            if left_out is not None:
                left_out.append(t["id"])
            if t["id"] == centre["id"]:
                return []
            continue
        for r in rr:
            if r["id"] not in seen:
                seen.add(r["id"])
                rows.append(r)
    return rows


OTHER_RADIUS = {"k4m": 0.45, "ksb": 0.85}     # deg: Mosaic3 36' square (half diagonal 0.42), 90Prime 1.16 deg square (0.82)


@lru_cache(maxsize=1)
def _other_exposures():
    """NSC DR2 exposures of Mosaic3 (k4m) and 90Prime (ksb), sorted by start, per instrument. Shipped with the package
    (data/nsc_dr2_k4m_ksb.csv.gz: the 71,164 rows of "SELECT instrument, mjd, exptime, ra, dec FROM nsc_dr2.exposure
    WHERE instrument IN ('k4m','ksb')", Data Lab, 27 Nov 2026; DR2 is final), so no query and no network."""
    from importlib.resources import files
    with gzip.open(files(__package__).joinpath("data/nsc_dr2_k4m_ksb.csv.gz").open("rb"), "rt") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for ins in OTHER_RADIUS:
        r = [x for x in rows if x["instrument"] == ins]
        g = lambda k: np.array([float(x[k]) for x in r], float)
        o = np.argsort(g("mjd"))
        out[ins] = (g("mjd")[o], g("exptime")[o] / 86400, np.radians(g("ra")[o]), np.radians(g("dec")[o]))
    return out


def sites(mjd, ra, dec, tol=2e-4):
    """MPC station of NSC DR2 single-night rows: 'W84' (DECam) unless the row lies, in time AND on the sky, inside a
    Mosaic3 exposure ('695', Mayall) or a 90Prime one ('V00', Bok): start - tol <= mjd <= start + exptime + tol and the
    exposure centre within OTHER_RADIUS. The object table holds all three instruments; north of Dec +30 a third or more
    of the single-night rows are Kitt Peak ones, whose parallax differs from CTIO's by ~0.2" at 40 au."""
    mjd, ra, dec = (np.atleast_1d(np.asarray(v, float)) for v in (mjd, ra, dec))
    out = np.full(len(mjd), "W84", dtype="<U3")
    if not len(mjd):
        return out
    a, d = np.radians(ra), np.radians(dec)
    for ins, (s, ex, era, edec) in _other_exposures().items():
        if not len(s):
            continue
        j = np.searchsorted(s, mjd + tol, side="right") - 1
        ok = j >= 0
        j = np.clip(j, 0, None)
        ok &= mjd <= s[j] + ex[j] + tol
        ok &= np.sin(d) * np.sin(edec[j]) + np.cos(d) * np.cos(edec[j]) * np.cos(a - era[j]) >= np.cos(np.radians(OTHER_RADIUS[ins]))
        out[ok] = STATIONS[ins]
    return out


def with_sites(d):
    """NSC detections (``detections``) plus d["site"], the MPC station of every row (``sites``)."""
    d["site"] = sites(d["mjd"], d["ra"], d["dec"])
    return d


def clean(rows, fwhm_range=(0.7, 3.0), max_flags=4):
    """Shape/flag cut against cosmic rays, trails and blends (real TNO detections: fwhm 1.2-2.2", flags 0-3)."""
    f = lambda r, k: float(r[k]) if r[k] else np.nan
    return [r for r in rows if fwhm_range[0] <= f(r, "fwhm") <= fwhm_range[1] and f(r, "flags") < max_flags]


def detections(rows, veto=True, fwhm_range=(0.7, 3.0)):
    """Orphan rows -> dict of arrays ra, dec, mjd, V (brightest band converted to V), night, id (and ndet, fwhm, flags,
    bmag = the brightest band magnitude, for ``dense``), after
    ``clean`` and (veto=True) dropping objects with a Gaia or Legacy Survey counterpart (static sources).
    veto="lsnd": a Legacy Survey counterpart counts only for objects measured once (ndet = 1): at a multi-exposure
    single-night object it is often the mover itself in the LS coadd (6 of 19 NSC detections of C/2014 UN271).
    fwhm_range: the shape cut of ``clean`` (the default is DECam's; rows of another instrument, cleaned by whoever made
    them: (0, 99)). Rows with an ``exposure`` column keep it as ``exp`` (several detectors exposed at one time)."""
    static = (lambda r: r["gaia"] or (r["ls"] and float(r["ndet"] or 0) <= 1)) if veto == "lsnd" else (lambda r: r["gaia"] or r["ls"])
    keep = [r for r in clean(rows, fwhm_range) if not veto or not static(r)]
    cols = list(MAG_COLUMNS.values())
    m = np.array([[float(r[k]) if r[k] and float(r[k]) < 50 else np.nan for k in cols] for r in keep]).reshape(-1, len(cols))
    off = np.array([VCOL[b] for b in MAG_COLUMNS])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # rows with no magnitude: nan
        V = np.nanmin(m + off, axis=1) if len(m) else np.zeros(0)
        bmag = np.nanmin(m, axis=1) if len(m) else np.zeros(0)
    g = lambda k: np.array([float(r[k]) for r in keep])
    opt = lambda k: np.array([float(r[k]) if r.get(k) else np.nan for r in keep])
    return dict(ra=g("ra"), dec=g("dec"), mjd=g("mjd"), V=V, night=night(g("mjd")), id=np.array([r["id"] for r in keep]),
                ndet=opt("ndet"), fwhm=opt("fwhm"), flags=opt("flags"), bmag=bmag,
                **({"exp": np.array([r["exposure"] for r in keep])} if keep and "exposure" in keep[0] else {}))


def measurements(object_ids, allow=False):
    """All nsc_dr2.meas rows (single-exposure measurements) of the given object ids. The query names the ids, i.e. the
    target's detections: only with ``allow`` (``--allow-ids``; designated objects), else net.OutboundBlocked."""
    net.require("ids", allow)
    ids = sorted(set(object_ids))
    rows = []
    for k in range(0, len(ids), 200):
        part = ",".join(f"'{i}'" for i in ids[k:k + 200])
        rows += tap("SELECT objectid, exposure, ccdnum, mjd, ra, dec, raerr, decerr, mag_auto, magerr_auto, filter, "
                    f"fwhm, flags FROM nsc_dr2.meas WHERE objectid IN ({part})")
    return rows


def exptimes(names):
    """Exposure time [s] of NSC DR2 exposures by name (any instrument)."""
    names = sorted(set(names))
    out = {}
    for k in range(0, len(names), 200):
        part = ",".join(f"'{n}'" for n in names[k:k + 200])
        out.update({r["exposure"]: float(r["exptime"]) for r in tap(f"SELECT exposure, exptime FROM nsc_dr2.exposure WHERE exposure IN ({part})")})
    return out


def objects_near(ra, dec, radius=1.0):
    """All NSC DR2 objects within ``radius`` arcsec (box) of (ra, dec). Unless net.OUTBOUND is "exact": from the
    objects of the whole 1 deg tile cell (``near``, cached), so the query never names (ra, dec)."""
    r = radius / 3600
    c = np.cos(np.radians(dec))
    if not net.exact():                 # ponytail: a whole cell of nsc_dr2.object (1e5-1e6 rows) per cell, cached once
        return near("nscobj", "SELECT id, ra, dec, mjd, deltamjd, ndet FROM nsc_dr2.object", ra, dec, r)
    return tap(f"SELECT id, ra, dec, mjd, deltamjd, ndet FROM nsc_dr2.object WHERE "
               f"ra BETWEEN {ra - r / c} AND {ra + r / c} AND dec BETWEEN {dec - r} AND {dec + r}")
