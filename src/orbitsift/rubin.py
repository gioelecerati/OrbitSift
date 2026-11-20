"""Rubin Observatory (LSST) detections as OrbitSift's standard tables (docs/RUBIN.md).

Three ways in, one way out. In: (a) public alerts from a community broker (``alerts``; Fink's REST service today,
``BROKERS`` is where ALeRCE or ANTARES go); (b) DiaSource and CcdVisit rows that a user with data rights saved from the
Rubin Science Platform (``adql`` writes the queries, ``table`` and ``ccdvisits`` read the answers: written against the
documented schema, NOT tested on real RSP data); (c) images in a Butler repository: not here yet. Out: single-night rows
in the columns of ``catalog.orphans`` and an exposure table in those of ``catalog.exposures``; ``write`` puts them where
``link --rows`` and ``seeds --rows`` read them.

A row is one DiaSource: a detection on a difference image (visit minus template), so stars and galaxies are already
gone and a mover that is not in the template keeps its whole flux. The column names are the Rubin alert schema's own
(lsst.v10_0 to v11_1 alerts, read on 20 Nov 2026), which brokers pass on unchanged and the RSP DiaSource table shares.

What ``select`` keeps: positive flux, bands g r i z y, no bad-pixel flag at the centre (``FLAGS``), not tied to a known
Solar System object by Rubin (ssObjectId empty), and a diaObject seen on ONE night only. That last rule is the static
veto: Rubin joins detections at one place (about 1") into a diaObject, so a variable star or a bad subtraction comes
back night after night under one id and a mover does not. It also drops a mover slower than about 1" per day (anything
nearer than ~3000 au only within days of a stationary point).

An exposure here is one detector of one visit (LSSTCam: 189 science sensors of 13.6' x 13.3'). Alerts carry no visit
table, so ``exposures`` rebuilds one from the detections themselves; see its docstring for what is exact and what is not.
"""
import csv
import gzip
import io
import json

import numpy as np

from . import config, net
from .catalog import night
from .link import AS, frame, from_plane
from .orbit import centre_ra, unit

SITE = "X05"                           # MPC code of the Rubin Observatory (Cerro Pachon)
TAI_UTC = 37.0 / 86400                 # ponytail: constant since 2017; a new leap second needs astropy's table here
EXPTIME = 30.0                         # s, nominal visit: the alerts' exposureTime is empty (lsst.v10_0 - v11_1)
PIX, NX, NY = 0.2, 4072, 4000          # LSSTCam science sensor: arcsec per pixel, pixels (ITL; e2v sensors: 4096 x 4004)
RADIUS = 0.111                         # deg: the circle inside one detector (half its short side); 0.159 holds it whole
CONE = 0.95                            # deg around a tile cell's centre: holds the tile box with its 0.15 deg margin
BANDS = {"g": "gmag", "r": "rmag", "i": "imag", "z": "zmag", "y": "ymag"}      # u: no column in the standard rows
FLAGS = ("isNegative", "glint_trail", "pixelFlags_bad", "pixelFlags_edge", "pixelFlags_saturatedCenter",
         "pixelFlags_streakCenter", "pixelFlags_crCenter", "pixelFlags_nodataCenter")
IDS = ("diaSourceId", "diaObjectId", "ssObjectId", "visit", "detector", "band")
NUM = ("midpointMjdTai", "ra", "dec", "raErr", "decErr", "x", "y", "psfFlux", "psfFluxErr", "snr", "ixx", "iyy", "ixxPSF",
       "iyyPSF", "reliability", "nDiaSources", "exposureTime")
COLUMNS = IDS + NUM + FLAGS            # the DiaSource columns used (nDiaSources is the diaObject's)
NEEDED = ("diaSourceId", "diaObjectId", "visit", "detector", "band", "midpointMjdTai", "ra", "dec", "psfFlux", "psfFluxErr")
ROWCOLS = ("id", "ra", "dec", "mjd", "deltamjd", "ndet", "gmag", "rmag", "imag", "zmag", "ymag", "vrmag", "class_star", "fwhm",
           "flags", "gaia", "ls", "exposure", "band", "mid", "raerr", "decerr", "magerr", "snr", "reliability", "obj")
EXPCOLS = ("exposure", "mjd", "ra", "dec", "filter", "exptime", "depth95", "fwhm", "nmeas", "radius")
FINK = "https://api.lsst.fink-portal.org/api/v1/"
_NULL = (None, "", "None", "null", "nan", "NaN")


# ---------------------------------------------------------------- DiaSource rows -> columns
def table(rows, prefix=""):
    """DiaSource rows (dicts of strings: csv.DictReader of a broker or TAP answer; ``prefix`` 'r:' for Fink's names)
    -> dict of arrays: the ``IDS`` as strings, the ``NUM`` as floats (nan where empty), ``bad`` (any of ``FLAGS`` set)
    and ``first`` (TAI MJD of the diaObject's first source, nan if the rows do not say: key 'first')."""
    for k in NEEDED:
        if rows and prefix + k not in rows[0]:
            raise ValueError(f"DiaSource rows without the column {prefix + k} (have: {', '.join(sorted(rows[0]))[:300]})")
    num = lambda k: np.array([float(r[k]) if r.get(k) not in _NULL else np.nan for r in rows], float)
    T = {k: np.array([str(r.get(prefix + k) or "").strip() for r in rows], str) for k in IDS}
    T.update({k: num(prefix + k) for k in NUM})
    T["bad"] = np.array([any(str(r.get(prefix + k)).lower() in ("true", "1", "t") for k in FLAGS) for r in rows], bool)
    T["first"] = num("first")
    return T


def _nights(T):
    """(night of each row, first night and last night of its diaObject) from the rows and ``first``."""
    nt = night(T["midpointMjdTai"] - TAI_UTC)
    f = np.where(np.isfinite(T["first"]), night(np.nan_to_num(T["first"], nan=0.0) - TAI_UTC), nt)
    _, inv = np.unique(T["diaObjectId"], return_inverse=True)
    lo, hi = np.full(inv.max() + 1 if len(inv) else 0, 1 << 60), np.full(inv.max() + 1 if len(inv) else 0, -1)
    np.minimum.at(lo, inv, np.minimum(nt, f))
    np.maximum.at(hi, inv, nt)
    return nt, lo[inv], hi[inv]


def select(T, known=False, min_reliability=0.0):
    """The rows a linker should see (bool per row): see the module docstring. known=True also keeps detections Rubin
    tied to a known object; min_reliability cuts on the alert's real/bogus score (0: no cut: detections of known
    TNOs go down to 0.5)."""
    _, lo, hi = _nights(T)
    _, inv, cnt = np.unique(T["diaObjectId"], return_inverse=True, return_counts=True)
    with np.errstate(invalid="ignore"):
        ok = (T["psfFlux"] > 0) & (T["psfFluxErr"] > 0) & np.isin(T["band"], list(BANDS)) & ~T["bad"] & (lo == hi)
        ok &= ~(T["reliability"] < min_reliability)
        ok &= ~((T["nDiaSources"] > cnt[inv.ravel()]) & ~np.isfinite(T["first"]))     # sources we do not see, first epoch unknown
    return ok if known else ok & np.isin(T["ssObjectId"], ("", "0"))


def fwhm(ixx, iyy):
    """FWHM [arcsec] of a Gaussian with second moments ixx, iyy [arcsec^2]."""
    with np.errstate(invalid="ignore"):
        return 2.3548 * np.sqrt((np.asarray(ixx, float) + np.asarray(iyy, float)) / 2)


def _exptime(T):
    return np.where(np.isfinite(T["exposureTime"]), T["exposureTime"], EXPTIME)


def _name(T):
    return np.char.add(np.char.add(T["visit"], "_"), T["detector"])


def orphans(T, **cuts):
    """The selected rows (``select(T, **cuts)``) in the columns of ``catalog.orphans``, as strings like a CSV read:
    id = diaSourceId; mjd = exposure START in UTC (mid-exposure minus half the exposure time, as NSC rows; ``mid`` keeps
    the mid-exposure UTC); deltamjd 0, ndet 1; the AB magnitude 31.4 - 2.5 log10(psfFlux [nJy]) in its band's column;
    fwhm = the source's own from its second moments, the PSF's where the shape fit failed; flags 0, no Gaia / Legacy
    Survey counterpart (the single-night rule did that job). Extra columns: exposure (visit_detector), band, mid,
    raerr, decerr ["], magerr, snr, reliability, obj (diaObjectId)."""
    k = np.flatnonzero(select(T, **cuts))
    mid, et = T["midpointMjdTai"][k] - TAI_UTC, _exptime(T)[k]
    mag, merr = 31.4 - 2.5 * np.log10(T["psfFlux"][k]), 1.0857 * T["psfFluxErr"][k] / T["psfFlux"][k]
    own, psf = fwhm(T["ixx"][k], T["iyy"][k]), fwhm(T["ixxPSF"][k], T["iyyPSF"][k])
    fw = np.where(np.isfinite(own), own, np.where(np.isfinite(psf), psf, 1.0))
    name = _name(T)[k]
    f = lambda x, fmt: "" if not np.isfinite(x) else format(x, fmt)
    out = []
    for j, i in enumerate(k):
        r = dict.fromkeys(ROWCOLS, "")
        r.update(id=str(T["diaSourceId"][i]), ra=f"{T['ra'][i]:.9f}", dec=f"{T['dec'][i]:.9f}", mjd=f"{mid[j] - et[j] / 172800:.8f}",
                 deltamjd="0", ndet="1", fwhm=f"{fw[j]:.3f}", flags="0", exposure=str(name[j]), band=str(T["band"][i]), mid=f"{mid[j]:.8f}",
                 raerr=f(T["raErr"][i] * 3600, ".4f"), decerr=f(T["decErr"][i] * 3600, ".4f"), magerr=f"{merr[j]:.4f}",
                 snr=f(T["snr"][i], ".2f"), reliability=f(T["reliability"][i], ".3f"), obj=str(T["diaObjectId"][i]))
        r[BANDS[T["band"][i]]] = f"{mag[j]:.4f}"
        out.append(r)
    return out


# ---------------------------------------------------------------- the exposure table, rebuilt
def exposures(T):
    """The exposure table rebuilt from ALL the DiaSource rows T (before ``select``: a negative or flagged detection
    still shows where and how deep the detector looked), one row per (visit, detector), in the columns of
    ``catalog.exposures`` plus ``radius`` [deg]:

    name      '<visit>_<detector>'
    mjd       exposure start, UTC: midpointMjdTai - 37 s - exptime / 2                      exact (given exptime)
    exptime   the rows' exposureTime, else the nominal 30 s                                 nominal today
    filt      band (y as 'Y')                                                               exact
    ra, dec   the detector's centre: each visit gets one linear map pixel -> sky (rotation and parity of the camera)
              fitted to the offsets between sources of the same detector, and every source then points at its
              detector's centre pixel; a visit with too few sources keeps the mean position of each detector's
              sources (up to 0.16 deg from the centre)                                      ~1" / approximate
    depth     5-sigma PSF depth 31.4 - 2.5 log10(5 x median psfFluxErr): of the detector with >= 10 rows, else of
              the visit                                                                     approximate
    fwhm      median PSF FWHM at the rows, from ixxPSF and iyyPSF                           exact where measured
    nmeas     rows

    A detector with no row in T is not in the table: where it looked, nothing can be said (no coverage is claimed)."""
    name = _name(T)
    un, first, inv = np.unique(name, return_index=True, return_inverse=True)
    n = len(un)
    mid, et = T["midpointMjdTai"] - TAI_UTC, _exptime(T)
    cnt = np.bincount(inv, minlength=n)
    ra, dec = np.full(n, np.nan), np.full(n, np.nan)
    med = lambda v, m: float(np.nanmedian(v[m])) if np.isfinite(v[m]).any() else np.nan
    depth, seeing, psf = np.full(n, np.nan), np.full(n, np.nan), fwhm(T["ixxPSF"], T["iyyPSF"])
    for v in np.unique(T["visit"]):
        rv = np.flatnonzero(T["visit"] == v)
        a0, d0 = centre_ra(T["ra"][rv]), float(T["dec"][rv].mean())
        R = frame(a0, d0)
        w = unit(T["ra"][rv], T["dec"][rv]) @ R.T
        th = w[:, :2] / w[:, 2:] / AS                              # arcsec in the visit's tangent plane
        px = np.c_[T["x"][rv], T["y"][rv]]
        e = inv[rv]
        ue, ei = np.unique(e, return_inverse=True)
        mean = lambda a: np.stack([np.bincount(ei, a[:, c]) for c in (0, 1)], 1) / np.bincount(ei)[:, None]
        mth, mpx = mean(th), mean(np.nan_to_num(px))
        A = None
        if np.isfinite(px).all() and len(rv) - len(ue) >= 3:      # offsets inside detectors: 2 x 2 unknowns
            A, _, rank, _ = np.linalg.lstsq(px - mpx[ei], th - mth[ei], rcond=None)
            if rank < 2 or not 0.8 < abs(np.linalg.det(A)) / PIX ** 2 < 1.25:
                A = None
        c = mth if A is None else mth + (np.array([NX / 2, NY / 2]) - mpx) @ A
        ra[ue], dec[ue] = from_plane(c * AS, a0, d0)
        dv = med(T["psfFluxErr"], rv)
        for q, x in enumerate(ue):
            m = rv[ei == q]
            depth[x] = med(T["psfFluxErr"], m) if len(m) >= 10 else dv
            seeing[x] = med(psf, m)
    with np.errstate(invalid="ignore", divide="ignore"):
        depth = np.where(depth > 0, 31.4 - 2.5 * np.log10(5 * depth), np.nan)
    return dict(name=un, mjd=(mid - et / 172800)[first], ra=ra, dec=dec, filt=np.array([{"y": "Y"}.get(b, b) for b in T["band"][first]]),
                exptime=et[first], depth=depth, fwhm=seeing, nmeas=cnt.astype(float), radius=np.full(n, RADIUS))


# ---------------------------------------------------------------- brokers
def _cached(name, get):
    """``get()`` (bytes) cached as <cache>/rubin/<name>.csv.gz."""
    path = config.cache_dir() / "rubin" / f"{name}.csv.gz"
    if path.exists():
        return gzip.decompress(path.read_bytes())
    b = get()
    path.parent.mkdir(parents=True, exist_ok=True)
    net.save(path, gzip.compress(b, mtime=0))
    return b


def _fink_csv(url, payload, need):
    """One Fink answer (CSV bytes), checked: Fink leaves out a column it does not know and answers an empty line for no
    rows, so a missing needed column is an error here, not an empty table."""
    b = net.fetch(FINK + url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
    rows = list(csv.DictReader(io.StringIO(b.decode())))
    miss = [c for c in need if rows and c not in rows[0]]
    if miss or (b.strip() and not rows and b"," not in b):
        raise net.ServiceError(f"Fink {url}: unexpected answer (missing {', '.join(miss)}): " + repr(b[:200]))
    return b


def _strip(b):
    """CSV bytes -> rows with the Rubin names (Fink's 'r:' and 'f:' prefixes dropped)."""
    return [{k.split(":", 1)[-1]: v for k, v in r.items()} for r in csv.DictReader(io.StringIO(b.decode()))]


def fink(t, start, stop):
    """One tile from the Fink broker: the latest alert of every diaObject FIRST seen between the dates (UTC,
    'YYYY-MM-DD') within ``CONE`` deg of the tile cell's centre, then every source of the objects that have more than
    one, all on that night (Fink's cone gives one row per object). Two kinds of request, both cached: the cone names
    the cell centre, the second one public diaObject ids of the whole cell; neither says which rows matter (class C)."""
    cols = ",".join("r:" + c for c in COLUMNS)
    name = f"fink_{t['id']}_{start}_{stop}"
    need = ["r:" + c for c in NEEDED]
    rows = _strip(_cached(name, lambda: _fink_csv("conesearch", {
        "ra": t["ra0"] + 0.5, "dec": t["dec0"] + 0.5, "radius": round(CONE * 3600), "startdate": start, "stopdate": stop,
        "columns": cols + ",f:firstDiaSourceMjdTaiFink", "output-format": "csv"}, need + ["r:nDiaSources", "f:firstDiaSourceMjdTaiFink"])))
    for r in rows:
        r["first"] = r.pop("firstDiaSourceMjdTaiFink", "")
    T = table(rows)
    nt, lo, hi = _nights(T)
    obj = {r["diaObjectId"]: r for r in rows}
    multi = sorted(T["diaObjectId"][(T["nDiaSources"] > 1) & (lo == hi)])
    for k in range(0, len(multi), 100):                           # ponytail: 100 ids per request, serial
        more = _strip(_cached(f"{name}_sources{k // 100}", lambda: _fink_csv("sources", {
            "diaObjectId": ",".join(multi[k:k + 100]), "columns": cols, "output-format": "csv"}, need)))
        for r in more:                                            # the object's fields come with its cone row only
            r.update(first=obj[r["diaObjectId"]]["first"], nDiaSources=obj[r["diaObjectId"]]["nDiaSources"])
        have = {r["diaSourceId"] for r in rows}
        rows += [r for r in more if r["diaSourceId"] not in have]
    return rows


BROKERS = {"fink": fink}       # name -> f(tile, start, stop) -> DiaSource rows (Rubin names, 'first' if known), tile-centred requests


def alerts(t, start, stop, broker="fink"):
    """DiaSource columns (``table``) of the public alerts in the box of tile t (``tiles.tile``: its cell plus the 0.15 deg
    margin) for diaObjects first seen between the dates. One tile, one cone around its cell centre (``BROKERS``, cached
    per tile and dates); the box is cut here. A larger region is a loop over its tiles."""
    if broker not in BROKERS:
        raise ValueError(f"unknown broker {broker!r} (have: {', '.join(BROKERS)})")
    return tile_rows(table(BROKERS[broker](t, start, stop)), t)


# ---------------------------------------------------------------- Rubin Science Platform (schema level; untested on real data)
RSP = {"dp1": dict(detector="CcdVisit", missing=("exposureTime", "isNegative", "glint_trail")),     # LSSTComCam, 2024
       "dp2": dict(detector="VisitDetector", missing=("exposureTime",))}                            # LSSTCam, 2025-26
CCDVISIT = ("visitId", "detector", "band", "ra", "dec", "expMidptMJD", "expTime", "seeing", "magLim")


def adql(box, mjd0, mjd1, release="dp2"):
    """The two ADQL queries to run on the RSP TAP service for box (ra0, ra1, dec0, dec1; RA not across 0) and the TAI MJD
    range -> dict(diasource, detectors). Tables and columns are those of the published schema of the release (``RSP``:
    DP1 calls the per-detector table CcdVisit and has no isNegative / glint_trail; neither has exposureTime). OrbitSift
    does not send them: it holds no RSP token. Run them in your own session, save the answers as CSV, and read them
    with ``table`` and ``ccdvisits``."""
    r = RSP[release]
    ra0, ra1, dec0, dec1 = box
    c = ", ".join(f"s.{k}" for k in COLUMNS if k != "nDiaSources" and k not in r["missing"])
    return dict(
        diasource=f"SELECT {c}, o.nDiaSources FROM {release}.DiaSource AS s JOIN {release}.DiaObject AS o ON s.diaObjectId = o.diaObjectId "
                  f"WHERE s.ra BETWEEN {ra0} AND {ra1} AND s.dec BETWEEN {dec0} AND {dec1} AND s.midpointMjdTai BETWEEN {mjd0} AND {mjd1}",
        detectors=f"SELECT {', '.join(CCDVISIT)} FROM {release}.{r['detector']} WHERE ra BETWEEN {ra0 - 0.3} AND {ra1 + 0.3} AND dec "
                  f"BETWEEN {dec0 - 0.3} AND {dec1 + 0.3} AND expMidptMJD BETWEEN {mjd0} AND {mjd1}")


def ccdvisits(rows):
    """CcdVisit (DP1) or VisitDetector (DP2) rows (dicts of strings, ``CCDVISIT`` columns) -> the exposure table, exact
    where ``exposures`` guesses: detector centre, exposure time, seeing; depth = magLim (5 sigma). expMidptMJD is taken
    as TAI, like midpointMjdTai (the schema says so for the Visit table's timestamps)."""
    g = lambda k: np.array([float(r[k]) if r.get(k) not in _NULL else np.nan for r in rows], float)
    i = lambda k: np.array([str(r[k]).strip().split(".")[0] for r in rows], str)
    et = np.where(np.isfinite(g("expTime")), g("expTime"), EXPTIME)
    return dict(name=np.char.add(np.char.add(i("visitId"), "_"), i("detector")), mjd=g("expMidptMJD") - TAI_UTC - et / 172800, ra=g("ra"),
                dec=g("dec"), filt=np.array([{"y": "Y"}.get(r["band"], r["band"]) for r in rows]), exptime=et, depth=g("magLim"),
                fwhm=g("seeing"), nmeas=np.full(len(rows), np.nan), radius=np.full(len(rows), RADIUS))


# ---------------------------------------------------------------- the standard files
def write(outdir, tid, rows, ex):
    """<outdir>/<tid>.csv.gz (the rows of one tile, ``ROWCOLS``) and <outdir>/exposures.csv (``EXPCOLS``: this table
    merged by name into the one already there) -> the two paths. They are what ``link --rows`` and ``seeds --rows
    --exposures`` read."""
    from pathlib import Path
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, ROWCOLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    net.save(out / f"{tid}.csv.gz", gzip.compress(buf.getvalue().encode(), mtime=0))
    p = out / "exposures.csv"
    old = {}
    if p.exists():
        with open(p, newline="") as f:
            old = {r["exposure"]: r for r in csv.DictReader(f)}
    f = lambda x: "" if isinstance(x, float) and not np.isfinite(x) else (f"{x:.8f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x))
    for j, nm in enumerate(ex["name"]):
        old[str(nm)] = dict(zip(EXPCOLS, [str(nm)] + [f(v.item() if hasattr(v, "item") else v) for v in (
            ex[k][j] for k in ("mjd", "ra", "dec", "filt", "exptime", "depth", "fwhm", "nmeas", "radius"))]))
    buf = io.StringIO()
    w = csv.DictWriter(buf, EXPCOLS, lineterminator="\n")
    w.writeheader()
    w.writerows(old[k] for k in sorted(old))
    net.save(p, buf.getvalue())
    return out / f"{tid}.csv.gz", p


def tile_rows(T, t):
    """The rows of T inside tile t's box (cell + margin)."""
    b = t["box"]
    m = ((T["ra"] - b[0]) % 360 <= b[1] - b[0]) & (T["dec"] >= b[2]) & (T["dec"] <= b[3])
    return {k: v[m] for k, v in T.items()}
