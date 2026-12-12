"""Archival DECam images from the NOIRLab Astro Data Archive: find the CCDs that contain a predicted
position, download single CCDs, and measure forced PSF photometry and astrometry there.

Pipeline-calibrated ("instcal") CCDs carry a TPV WCS; it is evaluated here directly (with astropy the
PV distortion terms were lost in our tests, a 20" error). Positions are tied to Gaia DR3 stars on the
same CCD; on 59 NSC DR2 detections the forced positions agree with the catalogue to 0.068" rms.
"""
import csv
import inspect
import io
import json
import math
import os
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from . import config, net
from .orbit import extent, predict

ARCHIVE = "https://astroarchive.noirlab.edu"
GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
PIX = 0.263                     # DECam pixel scale ["]
CCD_HALF = (0.152, 0.077)       # deg: half size of a DECam CCD in RA cos(Dec) and Dec
# point-source window on the free-width / PSF width ratio, by S/N: (snr_lo, snr_hi, ratio_lo, ratio_hi). Calibrated on 115
# detections of real objects (SNR >= 4, within 1"): 0.7-1.5 rejects 4 of 19 at S/N 4-6 and none of 96 above.
SHAPE_WINDOWS = ((4.0, 6.0, 0.5, 1.6), (6.0, float("inf"), 0.7, 1.5))


def point_like(snr, ratio):
    """True if a detection of this S/N with this PSF-width ratio (free fit / PSF) is a point source."""
    lo, hi = next(((a, b) for s0, s1, a, b in SHAPE_WINDOWS if s0 <= snr < s1), (0.7, 1.5))
    return bool(lo <= ratio <= hi)
D2R = np.pi / 180


def mjd_of(iso):
    """Archive date string -> UTC MJD."""
    t = iso.split("+")[0].replace(" ", "T")
    return (np.datetime64(t) - np.datetime64("1858-11-17T00:00:00")) / np.timedelta64(1, "s") / 86400


def archive_path(ra, dec, size=0.001):
    """Cache file of ``archive_hdus(ra, dec, size)``."""
    return config.cache_dir() / "archive" / f"vohdu2_{ra:.5f}_{dec:.5f}_{size:g}.json"   # vohdu_: maybe truncated


def archive_hdus(ra, dec, size=0.001):
    """Public and proprietary DECam instcal CCDs (HDUs) whose footprint touches a circle of radius
    ``size`` deg around (ra, dec): list of archive records (archive_filename, hdu_idx, md5sum,
    file_dateobs, ra_center, dec_center, filter, exposure, proposal, file_release_date, ...). Cached.

    The SIA service stops at ``limit`` rows and flags it (RESULTS.MORE); the query is then repeated with
    a 20x higher limit until it is complete (dense fields hold well over 5000 HDUs within 0.6 deg).

    Unless net.OUTBOUND is "exact", the search is centred on the 1 deg tile cell (``net.snap``) with a radius grown to
    cover the caller's circle, and CCDs are kept here when their centre is within size + the CCD half diagonal
    (a superset of the server's footprint test; callers match CCDs to positions themselves)."""
    if not net.exact():
        qra, qdec, grow = net.snap(ra, dec)
        rows = _archive_hdus(qra, qdec, math.ceil((size + grow) * 10) / 10)
        r = size + float(np.hypot(*CCD_HALF)) + 0.01
        return [x for x in rows if x.get("ra_center") is None or _sep(x["ra_center"], x["dec_center"], ra, dec) <= r]
    return _archive_hdus(ra, dec, size)


def _archive_hdus(ra, dec, size):
    path = archive_path(ra, dec, size)
    if path.exists():
        return json.loads(path.read_text())
    limit = 5000
    while True:
        q = urllib.parse.urlencode(dict(POS=f"{ra:.5f},{dec:.5f}", SIZE=size, VERB=3, format="json", limit=limit,
                                        proc_type="instcal", prod_type="image"))
        res = json.loads(net.fetch(f"{ARCHIVE}/api/sia/vohdu?{q}", timeout=300))
        if not (res and isinstance(res[0], dict) and res[0].get("RESULTS", {}).get("MORE")):
            break
        limit *= 20
    rows = [r for r in res[1:] if r.get("instrument", "decam") == "decam"]
    path.parent.mkdir(parents=True, exist_ok=True)
    net.save(path, json.dumps(rows))
    return rows



def ccd_path(rec, outdir):
    """Local file of ``retrieve(rec, outdir)``."""
    name = rec["archive_filename"].split("/")[-1].replace(".fits.fz", "")
    return Path(outdir) / f"{name}_{rec['hdu_idx']}.fits"


CCD_CACHE = os.environ.get("ORBITSIFT_CCDCACHE", "")   # persistent CCD cache (confirm: [confirm] ccd_cache); "" = none


def _whole_fits(path):
    """A FITS file in whole 2880-byte blocks that starts with SIMPLE (the check made on every download)."""
    n = path.stat().st_size
    with open(path, "rb") as f:
        return n > 0 and n % 2880 == 0 and f.read(6) == b"SIMPLE"


def retrieve(rec, outdir):
    """Download one CCD (primary header + that HDU) of an archive record; returns the local path.
    Gotcha: the archive's hdu_idx counts extensions from 0, the retrieve endpoint counts the primary
    HDU as 0, so the CCD is hdus=0,hdu_idx+1.
    With CCD_CACHE set, the file is <CCD_CACHE>/<md5sum>_<hdu_idx + 1>.fits (the survey's cache format): a hit makes no
    request and returns the cached path; a miss downloads there. The package never deletes from it."""
    if CCD_CACHE:
        path = Path(CCD_CACHE) / f"{rec['md5sum']}_{int(rec['hdu_idx']) + 1}.fits"
    else:
        path = ccd_path(rec, outdir)
    if path.exists() and not _whole_fits(path):          # a truncated cache file (an interrupted copy): set aside, fetch again
        path.replace(path.with_name(path.name + ".bad"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        b = net.fetch(f"{ARCHIVE}/api/retrieve/{rec['md5sum']}/?hdus=0,{rec['hdu_idx'] + 1}", timeout=600)
        if not b.startswith(b"SIMPLE") or len(b) % 2880:              # FITS: 2880-byte blocks
            raise net.ServiceError(f"NOIRLab archive: not a complete FITS file ({len(b)} bytes)")
        net.save(path, b)
    return path


class TPV:
    """TPV (tangent plane + polynomial) WCS of a DECam Community Pipeline header."""

    def __init__(self, h):
        self.h = h

    def pix2world(self, x, y):
        """0-based pixel -> RA, Dec [deg]."""
        h = self.h
        dx, dy = np.asarray(x, float) + 1 - h["CRPIX1"], np.asarray(y, float) + 1 - h["CRPIX2"]
        u = h["CD1_1"] * dx + h["CD1_2"] * dy
        v = h["CD2_1"] * dx + h["CD2_2"] * dy

        def poly(k, a, b):
            p = lambda i: h.get(f"PV{k}_{i}", 0.0)
            r = np.hypot(a, b)
            return (p(0) + p(1) * a + p(2) * b + p(3) * r + p(4) * a * a + p(5) * a * b + p(6) * b * b
                    + p(7) * a ** 3 + p(8) * a * a * b + p(9) * a * b * b + p(10) * b ** 3)
        xi = (poly(1, u, v) if "PV1_1" in h else u) * D2R
        eta = (poly(2, v, u) if "PV2_1" in h else v) * D2R
        a0, d0 = h["CRVAL1"] * D2R, h["CRVAL2"] * D2R
        den = np.cos(d0) - eta * np.sin(d0)
        return (a0 + np.arctan2(xi, den)) / D2R % 360, np.arctan2(np.sin(d0) + eta * np.cos(d0), np.hypot(xi, den)) / D2R

    def world2pix(self, ra, dec):
        """RA, Dec [deg] -> 0-based pixel (Newton iterations from the CCD centre)."""
        ra, dec = np.atleast_1d(ra).astype(float), np.atleast_1d(dec).astype(float)
        x = np.full(ra.shape, self.h["NAXIS1"] / 2.0)
        y = np.full(ra.shape, self.h["NAXIS2"] / 2.0)
        c = np.cos(dec * D2R)
        for _ in range(6):
            r0, d0 = self.pix2world(x, y)
            r1, d1 = self.pix2world(x + 1, y)
            r2, d2 = self.pix2world(x, y + 1)
            a, b = ((r1 - r0 + 180) % 360 - 180) * c, ((r2 - r0 + 180) % 360 - 180) * c
            cc, dd = d1 - d0, d2 - d0
            fx, fy = ((ra - r0 + 180) % 360 - 180) * c, dec - d0
            det = a * dd - b * cc
            x, y = x + (dd * fx - b * fy) / det, y + (a * fy - cc * fx) / det
        return x, y


def open_ccd(path):
    """-> primary header, CCD header, data (float), TPV wcs, mid-exposure UTC MJD."""
    from astropy.io import fits
    from astropy.time import Time
    with fits.open(path) as f:
        h0 = dict(f[0].header)
        ext = next(h for h in f[1:] if h.data is not None)
        h1, d = dict(ext.header), ext.data.astype(float)
    mid = Time(h0["DATE-OBS"], scale="utc").mjd + h0["EXPTIME"] / 2 / 86400
    return h0, h1, d, TPV(h1), mid


GAIA_COLS = "ra, dec, pmra, pmdec, phot_g_mean_mag"
_gaia_bulk = []                 # (ra, dec, radius, gmax, header, rows, row ra, row dec) from gaia_prefetch


def _sep(a, d, a0, d0):
    """Angular separation [deg]."""
    a, d, a0, d0 = (np.radians(x) for x in (a, d, a0, d0))
    return np.degrees(np.arccos(np.clip(np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0), -1, 1)))


def _gaia_query(where, gmax):
    q = f"SELECT {GAIA_COLS} FROM gaiadr3.gaia_source WHERE ({where}) AND phot_g_mean_mag < {gmax}"
    data = urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode()
    return net.fetch(GAIA_TAP, data, timeout=600).decode()


def _circle(ra, dec, radius):
    return f"1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius}))"


def gaia_prefetch(centres, radius=0.09, gmax=20.5, per_query=40):
    """Fetch Gaia DR3 stars for many CCDs in a few TAP queries (``per_query`` circles each, instead of one
    ~1 min query per CCD). centres: [(ra, dec)] of the planned ``gaia_stars`` calls; a later
    ``gaia_stars(ra, dec, r)`` whose circle lies inside one of these is cut from the bulk rows and cached
    as usual. ``radius`` must exceed 0.07 deg by the centre error. Held in memory for this process. Best effort:
    a group the ESA archive does not answer is left to ``gaia_stars`` (and its Data Lab fallback). A no-op unless
    net.OUTBOUND is "exact" (``gaia_stars`` then reads per-tile caches)."""
    if not net.exact():
        return
    todo = [(float(a), float(d)) for a, d in centres]
    for k in range(0, len(todo), per_query):
        ch = todo[k:k + per_query]
        try:
            txt = _gaia_query(" OR ".join(_circle(a, d, radius) for a, d in ch), gmax)
        except net.ServiceError:
            continue
        if not txt.startswith("ra,"):
            continue
        lines = [x for x in txt.splitlines() if x]
        rows = list(csv.reader(lines[1:]))
        ra = np.array([float(r[0]) for r in rows])
        de = np.array([float(r[1]) for r in rows])
        for a, d in ch:
            _gaia_bulk.append((a, d, radius, gmax, lines[0], lines[1:], ra, de))


GAIA_GRID = 0.1                 # deg: cells of the Data Lab fallback (RA and Dec)


def _gaia_grid(ra, dec, radius, gmax):
    """The rows of ``_gaia_query`` for one circle from Data Lab's copy of Gaia DR3 (gaia_dr3.gaia_source), put
    together from cached boxes of a fixed 0.1-deg grid (neighbouring CCDs share them) -> the same CSV text (columns
    GAIA_COLS; the values as Data Lab prints them)."""
    from . import catalog
    g = GAIA_GRID
    c = max(np.cos(np.radians(min(89.9, abs(dec) + radius))), 1e-3)
    rows = []
    for i in range(int(np.floor((dec - radius) / g)), int(np.floor((dec + radius) / g)) + 1):
        for j in sorted({k % round(360 / g) for k in range(int(np.floor((ra - radius / c) / g)), int(np.floor((ra + radius / c) / g)) + 1)}):
            a0, d0 = j * g, i * g
            rows += catalog.cached(f"gaia3grid_{j}_{i}_{gmax:g}", f"SELECT {GAIA_COLS} FROM gaia_dr3.gaia_source WHERE "
                                   f"ra >= {a0:.1f} AND ra < {a0 + g:.1f} AND dec >= {d0:.1f} AND dec < {d0 + g:.1f} "
                                   f"AND phot_g_mean_mag < {gmax}")
    rows = [r for r in rows if r.get("ra")]
    keep = [r for r, s in zip(rows, _sep(np.array([float(r["ra"]) for r in rows]), np.array([float(r["dec"]) for r in rows]),
                                         ra, dec)) if s <= radius] if rows else []
    cols = [k.strip() for k in GAIA_COLS.split(",")]
    return "\n".join([",".join(cols)] + [",".join(r[k] for k in cols) for r in keep]) + "\n"


def gaia_rows(ra, dec, radius, gmax=20.5, colours=False):
    """Gaia DR3 rows (ra, dec, pmra, pmdec, phot_g_mean_mag; with ``colours`` also phot_bp_mean_mag, phot_rp_mean_mag;
    G < gmax) within radius deg, from the per-tile cache of ``catalog.near`` (Data Lab TAP; no request names (ra, dec))."""
    from .catalog import near
    cols = GAIA_COLS + (", phot_bp_mean_mag, phot_rp_mean_mag" if colours else "")
    rows = near(f"gaia3t{'c' if colours else ''}{gmax:g}", f"SELECT {cols} FROM gaia_dr3.gaia_source", ra, dec, radius,
                f" AND phot_g_mean_mag < {gmax:g}")
    if not rows:
        return rows
    return [rows[i] for i in np.flatnonzero(_sep(np.array([float(x["ra"]) for x in rows]), np.array([float(x["dec"]) for x in rows]), ra, dec) <= radius)]


def gaia_stars(ra, dec, radius=0.07, gmax=20.5):
    """Gaia DR3 stars (ra, dec, pmra, pmdec, phot_g_mean_mag) within radius deg; cached. Unless net.OUTBOUND is
    "exact", ``gaia_rows`` (per 1 deg tile). Exact mode: the ESA archive at (ra, dec); when it does not answer (or answers
    with an error page), Data Lab on a fixed 0.1-deg grid (``_gaia_grid``): a frame is then calibrated, not lost to a
    calibration-service outage."""
    if not net.exact():
        rows = gaia_rows(ra, dec, radius, gmax)
        f = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
        return dict(ra=f("ra"), dec=f("dec"), pmra=f("pmra"), pmdec=f("pmdec"), g=f("phot_g_mean_mag"))
    path = config.cache_dir() / "gaia" / f"{ra:.4f}_{dec:.4f}_{radius:g}.csv"
    if path.exists() and not _whole_fits(path):          # a truncated cache file (an interrupted copy): set aside, fetch again
        path.replace(path.with_name(path.name + ".bad"))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        bulk = next((b for b in _gaia_bulk if b[3] == gmax and _sep(ra, dec, b[0], b[1]) + radius <= b[2]), None)
        if bulk:                                    # same rows as the direct query (row order aside)
            m = np.flatnonzero(_sep(bulk[6], bulk[7], ra, dec) <= radius)
            txt = "\n".join([bulk[4]] + [bulk[5][i] for i in m]) + "\n"
        else:
            try:
                txt = _gaia_query(_circle(ra, dec, radius), gmax)
                if not txt.startswith("ra,"):                           # an error page, not the CSV: never cache it
                    raise net.ServiceError("Gaia TAP: unexpected answer " + txt[:200])
            except net.ServiceError:
                txt = _gaia_grid(ra, dec, radius, gmax)
        net.save(path, txt)
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    f = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    return dict(ra=f("ra"), dec=f("dec"), pmra=f("pmra"), pmdec=f("pmdec"), g=f("phot_g_mean_mag"))


def gauss_fit(img, x0, y0, s, sig, free_s=False, R=None):
    """Circular Gaussian fit (background already removed) on a disc of radius R px around (x0, y0).
    p = [flux, x, y(, s)]; returns p, 1-sigma errors, reduced chi2."""
    R = R or max(2.5 * s * 2.355, 6)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    m = np.hypot(xx - x0, yy - y0) <= R
    X, Y, D = xx[m], yy[m], img[m]

    def model(p):
        ss = p[3] if free_s else s
        return p[0] / (2 * np.pi * ss * ss) * np.exp(-((X - p[1]) ** 2 + (Y - p[2]) ** 2) / (2 * ss * ss))
    p0 = [max(D.sum(), 1.0), x0, y0] + ([s] if free_s else [])
    k = least_squares(lambda p: (D - model(p)) / sig, p0, method="lm", max_nfev=200)
    c2 = 2 * k.cost / max(1, len(D) - len(p0))
    try:
        cov = np.linalg.inv(k.jac.T @ k.jac) * max(1.0, c2)
    except np.linalg.LinAlgError:
        cov = np.full((len(p0), len(p0)), np.inf)
    return k.x, np.sqrt(np.diag(cov)), c2


def psf_flux(img, x, y, s, sig):
    """PSF-weighted flux at a fixed position -> (flux, error)."""
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    P = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    P /= P.sum()
    m = P > P.max() * 1e-3
    return float((P[m] * img[m]).sum() / (P[m] ** 2).sum()), float(sig / np.sqrt((P[m] ** 2).sum()))


def background(st, r_in=12):
    """Clipped median and robust sigma of a stamp outside radius r_in px."""
    yy, xx = np.mgrid[:st.shape[0], :st.shape[1]]
    c = st.shape[0] // 2
    a = st[np.hypot(xx - c, yy - c) >= r_in]
    a = a[np.isfinite(a)]
    for _ in range(5):
        med, sd = np.median(a), 1.4826 * np.median(np.abs(a - np.median(a)))
        a = a[np.abs(a - med) < 3 * sd]
    return float(np.median(a)), float(1.4826 * np.median(np.abs(a - np.median(a))))


def stamp(d, x, y, h=25):
    """(2h+1)^2 cut around pixel (x, y) and its origin, or (None, None) near the edge."""
    xi, yi = int(round(float(x))), int(round(float(y)))
    if not (h <= xi < d.shape[1] - h and h <= yi < d.shape[0] - h):
        return None, None
    return d[yi - h:yi + h + 1, xi - h:xi + h + 1].astype(float), (xi - h, yi - h)


def _gaia_at(ra, dec, mid):
    """Gaia DR3 stars near (ra, dec) at epoch ``mid`` (proper motions applied): ra, dec, G."""
    G = gaia_stars(ra, dec)
    yr = 2016.0 + (mid - 57388.5) / 365.25
    gra = G["ra"] + np.nan_to_num(G["pmra"]) * (yr - 2016) / 3.6e6 / np.cos(np.radians(G["dec"]))
    gde = G["dec"] + np.nan_to_num(G["pmdec"]) * (yr - 2016) / 3.6e6
    return gra, gde, G["g"]


def _clean_star(h1, d, x, y, g):
    """Calibration star: G 17-20.3, its 25 px stamp on the CCD, finite and below 0.7 x SATURATE."""
    if not 17.0 <= g <= 20.3:
        return False
    st, o = stamp(d, x, y, 12)
    return not (st is None or st.max() > 0.7 * h1.get("SATURATE", 40000) or not np.isfinite(st).all())


def star_calibration(h1, d, wcs, mid, ra, dec):
    """Gaia stars (G 17-20.3, unsaturated) near (ra, dec) on this CCD: median WCS offset (measured -
    Gaia) ["], PSF sigma [px] and aperture correction."""
    gra, gde, g = _gaia_at(ra, dec, mid)
    if not len(gra):
        return dict(n=0)
    x, y = wcs.world2pix(gra, gde)
    rows = []
    for k in range(len(gra)):
        if not _clean_star(h1, d, x[k], y[k], g[k]):
            continue
        st, o = stamp(d, x[k], y[k], 12)
        bg, sg = background(st, 8)
        im = st - bg
        p, e, _ = gauss_fit(im, x[k] - o[0], y[k] - o[1], 2.0, sg, free_s=True, R=7)
        if not (0.8 < p[3] < 6 and p[0] > 30 * sg * p[3] and e[1] < 0.1):
            continue
        yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
        ap = im[np.hypot(xx - p[1], yy - p[2]) <= 3 * 2.355 * p[3]].sum()
        r_, d_ = wcs.pix2world(p[1] + o[0], p[2] + o[1])
        rows.append((((r_ - gra[k] + 180) % 360 - 180) * np.cos(np.radians(gde[k])) * 3600, (d_ - gde[k]) * 3600, p[3], ap / p[0],
                     float(r_), float(d_), p[0]))
    r = np.array(rows, float).reshape(-1, 7)
    if len(r) < 3:
        return dict(n=len(r))
    return dict(n=len(r), dra=float(np.median(r[:, 0])), ddec=float(np.median(r[:, 1])), s=float(np.median(r[:, 2])),
                apc=float(np.median(r[:, 3])), phot=r[:, 4:7].tolist())        # ra, dec, Gaussian flux of each star


# legacypipe ps1_to_decam colour terms: DECam = PS1 + sum(c_k (g - i)^k), g - i of PS1
PS1_TO_DECAM = {"g": [0.00062, 0.03604, 0.01028, -0.00613], "r": [0.00495, -0.08435, 0.03222, -0.01140],
                "i": [0.00904, -0.04171, 0.00566, -0.00829], "z": [0.02583, -0.07690, 0.02824, -0.00898]}
PS1_MAST = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"


def band_of(filt):
    """FILTER header -> photometric band with a Gaia transformation: DECam 'g DECam SDSS c0001 ...' -> 'g', 'VR DECam ...' -> 'VR',
    'Y DECam ...' -> 'Y'; MegaCam 'r.MP9602', Pan-STARRS 'r.00000', VST 'r_SDSS' -> 'r'. Anything else (u, gri, w, narrow bands) -> None."""
    t = str(filt or "").split()[0] if str(filt or "").split() else ""
    if t in ("VR", "Y"):
        return t
    t = re.split(r"[._]", t)[0]
    return t if t in ("g", "r", "i", "z", "y") else None


def gaia_band(G, bp, rp, band, decam=True):
    """Magnitude in ``band`` of stars with Gaia DR3 G, BP, RP (NaN outside 0.5 < BP-RP < 2.0). Gaia -> SDSS (Riello et al. 2021,
    table 5.7), SDSS -> PS1 (Tonry et al. 2012); for DECam then PS1 -> DECam with the legacypipe colour terms (PS1_TO_DECAM, in
    PS1 g-i). DECam Y: PS1 y (no published term; <= 0.05). VR: Gaia G (the VR - G zero-point offset of DECam is ~0.01).
    Expected systematic <= 0.05 mag against PS1 DR2 field stars (16 of 17 DECam exposures within 0.05, 12 Dec 2026)."""
    G = np.asarray(G, float)
    if band == "VR":
        return G.copy()
    x = np.asarray(bp, float) - np.asarray(rp, float)
    sg = G - (0.2199 - 0.6365 * x - 0.1548 * x ** 2 + 0.0064 * x ** 3)
    sr = G - (-0.09837 + 0.08592 * x + 0.1907 * x ** 2 - 0.1701 * x ** 3 + 0.02263 * x ** 4)
    si = G - (-0.293 + 0.6404 * x - 0.09609 * x ** 2 - 0.002104 * x ** 3)
    sz = G - (-0.4619 + 0.8992 * x - 0.08271 * x ** 2 + 0.005029 * x ** 3)
    c = sg - sr
    p = dict(g=sg - 0.011 - 0.125 * c - 0.015 * c * c, r=sr + 0.001 - 0.006 * c - 0.002 * c * c, i=si + 0.004 - 0.014 * c + 0.001 * c * c,
             z=sz - 0.013 + 0.040 * c - 0.001 * c * c, y=sz + 0.031 - 0.106 * c + 0.011 * c * c)
    b = "y" if band == "Y" else band
    m = p[b] + (sum(k * (p["g"] - p["i"]) ** n for n, k in enumerate(PS1_TO_DECAM[b])) if decam and b in PS1_TO_DECAM else 0.0)
    return np.where((x > 0.5) & (x < 2.0), m, np.nan)


def ps1_offset(phot, band, magzero, apc, ra, dec, radius=0.075):
    """Zero-point offset of a CCD against Pan-STARRS1 DR2 on the DECam system: the field stars measured like the target
    (``phot``: ra, dec, Gaussian flux, from star_calibration; magnitude = magzero - 2.5 log10(flux x apc)) against PS1 mean
    PSF magnitudes within ``radius`` deg, transformed with the legacypipe colour terms (16.5-20.5 mag, 0.3 < g-i < 2.7).
    Add ``offset`` to a CP magnitude to put it on the PS1-based scale (colours: the Sun's g-r comes out 0.44).
    -> dict(n, offset, mad) or None (no PS1 south of Dec -30, other bands, too few stars)."""
    if band not in PS1_TO_DECAM or dec < -30 or not phot or not magzero:
        return None
    import csv
    name = config.cache_dir() / "ps1" / f"ps1_{ra:.3f}_{dec:.3f}_{radius:g}.csv"
    if not name.exists():
        q = urllib.parse.urlencode(dict(ra=f"{ra:.5f}", dec=f"{dec:.5f}", radius=radius, columns="[raMean,decMean,gMeanPSFMag,"
                                        f"iMeanPSFMag,{band}MeanPSFMag]", **{"nDetections.gte": 5}))
        txt = net.fetch(f"{PS1_MAST}?{q}", timeout=300)
        name.parent.mkdir(parents=True, exist_ok=True)
        net.save(name, txt)
    rows = list(csv.DictReader(io.StringIO(name.read_text())))
    if not rows:
        return None
    P = np.array([[float(x.get(k) or "nan") for k in ("raMean", "decMean", "gMeanPSFMag", "iMeanPSFMag", f"{band}MeanPSFMag")]
                  for x in rows])
    S = np.array(phot, float)
    sm = magzero - 2.5 * np.log10(np.clip(S[:, 2] * apc, 1e-9, None))
    d = np.hypot((P[None, :, 0] - S[:, None, 0]) * np.cos(np.radians(S[:, None, 1])), P[None, :, 1] - S[:, None, 1]) * 3600
    j = np.argmin(d, 1)
    ok = d[np.arange(len(S)), j] < 1.0
    g, i, b = P[j[ok], 2], P[j[ok], 3], P[j[ok], 4]
    gi = g - i
    good = (g > 0) & (i > 0) & (b > 16.5) & (b < 20.5) & (gi > 0.3) & (gi < 2.7)
    if good.sum() < 3:
        return None
    dm = b[good] + sum(c * gi[good] ** n for n, c in enumerate(PS1_TO_DECAM[band])) - sm[ok][good]
    return dict(n=int(good.sum()), offset=float(np.median(dm)), mad=float(1.4826 * np.median(np.abs(dm - np.median(dm)))))


def measure(path, pred_fn):
    """Forced measurement on one CCD. pred_fn(mid_mjd) -> (ra, dec, cov (2, 2) ["^2]) of the prediction.

    Forced PSF flux at the prediction, then a free Gaussian fit started at the matched-filter peak
    inside the 3-sigma ellipse (prediction covariance + PSF). The position is corrected by the Gaia
    offset of the CCD (``ra``, ``dec``); ``ra_raw``, ``dec_raw`` keep the plain CP WCS position.
    Returns (dict, stamp or None)."""
    h0, h1, d, w, mid = open_ccd(path)
    a0, d0, C = pred_fn(mid)
    S = star_calibration(h1, d, w, mid, a0, d0)
    s = S.get("s", (h1.get("FWHM", 4.5) or 4.5) / 2.355)
    out = dict(file=Path(path).name, mid=mid, date_obs=h0["DATE-OBS"], exptime=h0["EXPTIME"],
               filt=str(h0.get("FILTER", "")).split()[0] if h0.get("FILTER") else "", magzero=h0.get("MAGZERO"),
               observer=h0.get("OBSERVER"), propid=h0.get("PROPID"), pred=[a0, d0], pred_cov=np.asarray(C).tolist(),
               stars=S, fwhm=float(s * 2.355 * PIX))
    x, y = w.world2pix(a0, d0)
    st, o = stamp(d, x[0], y[0])
    if st is None or not np.isfinite(st).all():
        out["err"] = "edge or bad pixels"
        return out, None
    bg, sg = background(st)
    im = st - bg
    px, py = float(x[0] - o[0]), float(y[0] - o[1])
    f0, e0 = psf_flux(im, px, py, s, sg)
    out.update(bg=bg, sig=sg, flux_forced=f0, snr_forced=f0 / e0)
    Ci = np.linalg.inv(np.asarray(C) + np.eye(2) * (s * PIX) ** 2)
    xi, yi = _peak(im, o, w.pix2world, a0, d0, Ci, s)
    pf, ef, c2 = gauss_fit(im, xi, yi, s, sg)
    pfs, _, _ = gauss_fit(im, pf[1], pf[2], s, sg, free_s=True)
    f1, e1 = psf_flux(im, pf[1], pf[2], s, sg)
    ra_raw, dec_raw = (float(v) for v in w.pix2world(pf[1] + o[0], pf[2] + o[1]))
    flux = pf[0] * S.get("apc", 1.0)
    zp = out["magzero"]
    out.update(x=float(pf[1] + o[0]), y=float(pf[2] + o[1]), **_tie(ra_raw, dec_raw, S, a0, d0, C, Ci),
               sx=float(ef[1] * PIX), sy=float(ef[2] * PIX), snr_fit=f1 / e1, flux=float(flux), chi2=c2,
               mag=float(zp - 2.5 * np.log10(flux)) if flux > 0 and zp else None,
               magerr=float(1.0857 * ef[0] / pf[0]) if pf[0] > 0 else None, s_ratio=float(pfs[3] / s))
    try:                                         # the same magnitude on the PS1-based scale, for colours
        if net.exact():
            ps1 = ps1_offset(S.get("phot"), out["filt"], zp, S.get("apc", 1.0), a0, d0)
        else:                                    # the CCD's centre (field level), radius covering the CCD
            ca, cd = (float(v) for v in w.pix2world(d.shape[1] / 2, d.shape[0] / 2))
            ps1 = ps1_offset(S.get("phot"), out["filt"], zp, S.get("apc", 1.0), ca, cd, radius=0.2)
    except net.ServiceError:
        ps1 = None
    if ps1 and out["mag"] is not None:
        out.update(ps1=ps1, mag_ps1=out["mag"] + ps1["offset"])
    return out, (im, (px, py), (float(pf[1]), float(pf[2])))


def _peak(im, o, pix2world, a0, d0, Ci, s):
    """Start of the target fit: matched-filter peak of stamp ``im`` (origin ``o``) inside the 3-sigma ellipse
    (inverse covariance Ci ["^-2]) around the prediction (a0, d0) -> stamp pixel (x, y)."""
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
    rr, dd = pix2world(xx.ravel() + o[0], yy.ravel() + o[1])
    off = np.c_[((rr - a0 + 180) % 360 - 180) * np.cos(np.radians(d0)) * 3600, (dd - d0) * 3600]
    dm = np.sqrt(np.einsum("ij,jk,ik->i", off, Ci, off)).reshape(im.shape)
    mf = gaussian_filter(im, s)
    mf[dm > 3] = -np.inf
    yi, xi = np.unravel_index(np.argmax(mf), mf.shape)
    return xi, yi


def _tie(ra_raw, dec_raw, S, a0, d0, C, Ci):
    """Raw WCS position -> Gaia-tied ra, dec (minus the CCD's star offset S, if >= 3 stars), offset from the
    prediction ["] and its Mahalanobis distances (prediction covariance C; Ci = inverse of C + PSF)."""
    ra, de = ra_raw, dec_raw
    if S.get("n", 0) >= 3:
        ra -= S["dra"] / 3600 / np.cos(np.radians(de))
        de -= S["ddec"] / 3600
    o_ = np.array([((ra - a0 + 180) % 360 - 180) * np.cos(np.radians(d0)) * 3600, (de - d0) * 3600])
    return dict(ra=ra, dec=de, ra_raw=ra_raw, dec_raw=dec_raw, offset=o_.tolist(),
                dmah=float(np.sqrt(o_ @ np.linalg.inv(C) @ o_)), dmah_psf=float(np.sqrt(o_ @ Ci @ o_)))


def _psf_phot(d, err, x, y, fwhm, n, bkg, free_fwhm=False, fixed_xy=False):
    """photutils PSFPhotometry of sources at pixel (x, y) arrays: circular Gaussian PRF (fwhm [px] fixed unless
    ``free_fwhm``), fit box n x n px, local background ``bkg``, pixel errors ``err`` -> results table."""
    from astropy.table import Table
    from photutils.psf import CircularGaussianPRF, PSFPhotometry
    m = CircularGaussianPRF(fwhm=fwhm)
    m.fwhm.fixed, m.x_0.fixed, m.y_0.fixed = not free_fwhm, fixed_xy, fixed_xy
    kw = "local_bkg_estimator" if "local_bkg_estimator" in inspect.signature(PSFPhotometry).parameters else "localbkg_estimator"  # < 3.0
    ph = PSFPhotometry(m, (n, n), aperture_radius=fwhm, **{kw: bkg})
    return ph(d, error=err, init_params=Table(dict(x=np.atleast_1d(x), y=np.atleast_1d(y))))


def measure_photutils(path, pred_fn):
    """``measure`` with every measurement made by photutils (Bradley et al., doi:10.5281/zenodo.596036) and the
    WCS evaluated by astropy.wcs: pixel errors from Background2D (rms, 64 px boxes), local backgrounds from
    annuli (LocalBackground, MMM), PSF fits with PSFPhotometry (circular Gaussian PRF) of the Gaia field stars
    (free FWHM: median WCS offset, FWHM, aperture correction with aperture_photometry in 3 FWHM) and of the
    target (FWHM fixed to the stars'; forced flux at the prediction, then free position from the same start as
    ``measure``). Same fields as ``measure`` plus ``backend`` and ``photutils`` (version)."""
    from astropy.io import fits
    from astropy.stats import SigmaClip
    from astropy.wcs import WCS
    try:
        import photutils
        from photutils.aperture import CircularAperture, aperture_photometry
        from photutils.background import Background2D, LocalBackground, MedianBackground, MMMBackground
    except ImportError:
        raise ValueError("photutils is not installed: pip install 'orbitsift[photutils]'") from None
    h0, h1, d, _, mid = open_ccd(path)
    w = WCS(fits.Header({k: v for k, v in h1.items() if k not in ("HISTORY", "COMMENT", "")}))
    p2w = lambda x, y: w.all_pix2world(x, y, 0)
    a0, d0, C = pred_fn(mid)
    err = Background2D(d, 64, filter_size=3, sigma_clip=SigmaClip(3.0), bkg_estimator=MedianBackground()).background_rms
    gra, gde, g = _gaia_at(a0, d0, mid)
    S = dict(n=0)
    if len(gra):
        gx, gy = w.all_world2pix(gra, gde, 0)
        k = np.array([i for i in range(len(gra)) if _clean_star(h1, d, gx[i], gy[i], g[i])], int)
        if len(k):
            t = _psf_phot(d, err, gx[k], gy[k], 2.0 * 2.355, 15, LocalBackground(8, 15, bkg_estimator=MMMBackground()), free_fwhm=True)
            xf, yf, ff, sf = (np.asarray(t[c], float) for c in ("x_fit", "y_fit", "flux_fit", "fwhm_fit"))
            sf = sf / 2.355
            ok = ((0.8 < sf) & (sf < 6) & (ff > 30 * err[np.round(yf).astype(int).clip(0, d.shape[0] - 1),
                                                                 np.round(xf).astype(int).clip(0, d.shape[1] - 1)] * sf)
                  & (np.asarray(t["x_err"], float) < 0.1) & np.isfinite(xf + yf + ff))
            if ok.sum() >= 3:
                xf, yf, ff, sf, bk, k = xf[ok], yf[ok], ff[ok], sf[ok], np.asarray(t["local_bkg"], float)[ok], k[ok]
                aps = [CircularAperture((a, b), r=3 * 2.355 * c) for a, b, c in zip(xf, yf, sf)]
                apc = [(float(aperture_photometry(d, ap)["aperture_sum"][0]) - b * ap.area) / f for ap, b, f in zip(aps, bk, ff)]
                r_, d_ = p2w(xf, yf)
                S = dict(n=int(ok.sum()), dra=float(np.median(((r_ - gra[k] + 180) % 360 - 180) * np.cos(np.radians(gde[k])) * 3600)),
                         ddec=float(np.median((d_ - gde[k]) * 3600)), s=float(np.median(sf)), apc=float(np.median(apc)))
            else:
                S = dict(n=int(ok.sum()))
    s = S.get("s", (h1.get("FWHM", 4.5) or 4.5) / 2.355)
    out = dict(file=Path(path).name, mid=mid, date_obs=h0["DATE-OBS"], exptime=h0["EXPTIME"],
               filt=str(h0.get("FILTER", "")).split()[0] if h0.get("FILTER") else "", magzero=h0.get("MAGZERO"),
               observer=h0.get("OBSERVER"), propid=h0.get("PROPID"), pred=[a0, d0], pred_cov=np.asarray(C).tolist(),
               stars=S, fwhm=float(s * 2.355 * PIX), backend="photutils", photutils=photutils.__version__)
    x, y = (float(v) for v in w.all_world2pix(a0, d0, 0))
    st, o = stamp(d, x, y)
    if st is None or not np.isfinite(st).all():
        out["err"] = "edge or bad pixels"
        return out, None
    bkg = LocalBackground(12, 25, bkg_estimator=MMMBackground())
    bg, sg = float(np.ravel(bkg(d, x, y))[0]), float(err[int(round(y)), int(round(x))])
    fw, n = s * 2.355, 2 * int(max(2.5 * s * 2.355, 6)) + 1
    t0 = _psf_phot(d, err, x, y, fw, n, bkg, fixed_xy=True)[0]
    out.update(bg=bg, sig=sg, flux_forced=float(t0["flux_fit"]), snr_forced=float(t0["flux_fit"] / t0["flux_err"]))
    im = st - bg
    Ci = np.linalg.inv(np.asarray(C) + np.eye(2) * (s * PIX) ** 2)
    xi, yi = _peak(im, o, p2w, a0, d0, Ci, s)
    t = _psf_phot(d, err, xi + o[0], yi + o[1], fw, n, bkg)[0]
    tf = _psf_phot(d, err, t["x_fit"], t["y_fit"], fw, n, bkg, free_fwhm=True)[0]
    xf, yf, f, ef = (float(t[c]) for c in ("x_fit", "y_fit", "flux_fit", "flux_err"))
    ra_raw, dec_raw = (float(v) for v in p2w(xf, yf))
    flux = f * S.get("apc", 1.0)
    zp = out["magzero"]
    out.update(x=xf, y=yf, **_tie(ra_raw, dec_raw, S, a0, d0, C, Ci), sx=float(t["x_err"] * PIX), sy=float(t["y_err"] * PIX),
               snr_fit=f / ef, flux=float(flux), chi2=float(t["reduced_chi2"]) if "reduced_chi2" in t.colnames else None,
               mag=float(zp - 2.5 * np.log10(flux)) if flux > 0 and zp else None,
               magerr=float(1.0857 * ef / f) if f > 0 else None, s_ratio=float(tf["fwhm_fit"] / fw))
    return out, (im, (x - o[0], y - o[1]), (xf - o[0], yf - o[1]))


def target_queries(samples, t0, start_mjd, end_mjd, max_ext=13.0, site="W84"):
    """The archive searches of ``ccd_targets``: [(mjd, ra, dec)] of the best prediction, every >= 6 days
    on dates when the cloud's 95% extent is < 2 x max_ext arcsec."""
    mj = np.arange(start_mjd, end_mjd, 1.0) + 0.25
    RA, DE = predict(samples[:300], t0, mj, site)
    tight = [k for k in range(len(mj)) if extent(RA[:, k], DE[:, k])[0] < 2 * max_ext]
    ks, last = [], -99.0
    for k in tight:
        if mj[k] - last >= 6:
            ks.append(k)
            last = mj[k]
    return [(mj[k], float(RA[0, k]), float(DE[0, k])) for k in ks]


def ccd_targets(samples, t0, start_mjd, end_mjd, max_ext=13.0, site="W84", today=None, workers=None):
    """Archive CCDs that contain the predicted position on dates when the orbit cloud is tight
    (95% extent < 2 x max_ext arcsec). Only CCDs public by ``today`` (ISO date; default: now).
    Archive queries every >= 6 days along the track, 0.6 deg radius, ``workers`` at a time (default: the
    net max_concurrent setting)."""
    today = today or str(np.datetime64("today"))
    Q = target_queries(samples, t0, start_mjd, end_mjd, max_ext, site)
    hdus = {}
    with ThreadPoolExecutor(workers or int(net.settings["max_concurrent"])) as P:     # net keeps the host limits
        for (m, ra, dec), recs in zip(Q, P.map(lambda q: archive_hdus(q[1], q[2], 0.6), Q)):
            for x in recs:
                tm = mjd_of(x["file_dateobs"])
                if x.get("ra_center") is None or x.get("dec_center") is None:      # some archive rows have no centre
                    continue
                if abs(tm - m) <= 3.5 and x.get("file_release_date", "9999")[:10] <= today:
                    hdus[(x["archive_filename"], x["hdu_idx"])] = dict(x, mjd_arch=tm)
    L = list(hdus.values())
    if not L:
        return []
    RA, DE = predict(samples[:1], t0, np.array([h["mjd_arch"] for h in L]), site)
    keep = {}
    for j, h in enumerate(L):
        dx = ((RA[0, j] - h["ra_center"] + 180) % 360 - 180) * np.cos(np.radians(DE[0, j]))
        dy = DE[0, j] - h["dec_center"]
        if abs(dx) < CCD_HALF[0] and abs(dy) < CCD_HALF[1]:
            key = h["archive_filename"].split("/")[-1][:23]     # one exposure; prefer the reprocessed (ls9) version
            if key not in keep or ("ls9" in h["archive_filename"] and "ls9" not in keep[key]["archive_filename"]):
                keep[key] = h
    return sorted(keep.values(), key=lambda h: h["mjd_arch"])


def static_check(m, paths, min_dt=0.7):
    """Forced flux at the measured sky position of measurement ``m`` on CCDs from other nights among
    ``paths``: a source there means a static star or galaxy, not the mover. -> [dict(file, mid, filt, snr)]"""
    out = []
    for p in paths:
        try:
            h0, h1, d, w, mid = open_ccd(p)
        except Exception:
            continue
        if abs(mid - m["mid"]) < min_dt:
            continue
        x, y = w.world2pix(m["ra_raw"], m["dec_raw"])
        st, o = stamp(d, x[0], y[0])
        if st is None or not np.isfinite(st).all():
            continue
        bg, sg = background(st)
        f, e = psf_flux(st - bg, float(x[0] - o[0]), float(y[0] - o[1]), m["fwhm"] / 2.355 / PIX, sg)
        out.append(dict(file=Path(p).name, mid=mid, filt=str(h0.get("FILTER", "")).split()[0], snr=f / e))
    return out


def montage(stamps, labels, path):
    """Grid of stamps (needs matplotlib, the 'plots' extra): stamps = [(image, pred_xy, fit_xy)]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(stamps)
    nc = min(6, n)
    nr = (n + nc - 1) // nc
    fig, ax = plt.subplots(nr, nc, figsize=(2.2 * nc, 2.4 * nr), squeeze=False)
    for a in ax.ravel():
        a.set_axis_off()
    for a, (im, pxy, fxy), lab in zip(ax.ravel(), stamps, labels):
        med = np.nanmedian(im)
        sig = 1.4826 * np.nanmedian(np.abs(im - med)) or 1
        a.imshow(np.clip(np.arcsinh((im - med) / sig / 3), -0.7, 3.5), origin="lower", cmap="gray_r")
        a.add_patch(plt.Circle(pxy, 9, fill=False, ec="tab:red", lw=1))
        a.plot(*fxy, "+", color="tab:cyan", ms=8)
        a.set_title(lab, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
