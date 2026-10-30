"""Archival DECam images from the NOIRLab Astro Data Archive: find the CCDs that contain a predicted
position, download single CCDs, and measure forced PSF photometry and astrometry there.

Pipeline-calibrated ("instcal") CCDs carry a TPV WCS; it is evaluated here directly (with astropy the
PV distortion terms were lost in our tests, a 20" error). Positions are tied to Gaia DR3 stars on the
same CCD; on 59 NSC DR2 detections the forced positions agree with the catalogue to 0.068" rms.
"""
import csv
import io
import json
import os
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
    a 20x higher limit until it is complete (dense fields hold well over 5000 HDUs within 0.6 deg)."""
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
    path.write_text(json.dumps(rows))
    return rows


def ccd_path(rec, outdir):
    """Local file of ``retrieve(rec, outdir)``."""
    name = rec["archive_filename"].split("/")[-1].replace(".fits.fz", "")
    return Path(outdir) / f"{name}_{rec['hdu_idx']}.fits"


def retrieve(rec, outdir):
    """Download one CCD (primary header + that HDU) of an archive record; returns the local path.
    Gotcha: the archive's hdu_idx counts extensions from 0, the retrieve endpoint counts the primary
    HDU as 0, so the CCD is hdus=0,hdu_idx+1."""
    path = ccd_path(rec, outdir)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        b = net.fetch(f"{ARCHIVE}/api/retrieve/{rec['md5sum']}/?hdus=0,{rec['hdu_idx'] + 1}", timeout=600)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(b)
        os.replace(tmp, path)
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
    as usual. ``radius`` must exceed 0.07 deg by the centre error. Held in memory for this process."""
    todo = [(float(a), float(d)) for a, d in centres]
    for k in range(0, len(todo), per_query):
        ch = todo[k:k + per_query]
        txt = _gaia_query(" OR ".join(_circle(a, d, radius) for a, d in ch), gmax)
        lines = [x for x in txt.splitlines() if x]
        rows = list(csv.reader(lines[1:]))
        ra = np.array([float(r[0]) for r in rows])
        de = np.array([float(r[1]) for r in rows])
        for a, d in ch:
            _gaia_bulk.append((a, d, radius, gmax, lines[0], lines[1:], ra, de))


def gaia_stars(ra, dec, radius=0.07, gmax=20.5):
    """Gaia DR3 stars (ra, dec, pmra, pmdec, phot_g_mean_mag) within radius deg; cached."""
    path = config.cache_dir() / "gaia" / f"{ra:.4f}_{dec:.4f}_{radius:g}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        bulk = next((b for b in _gaia_bulk if b[3] == gmax and _sep(ra, dec, b[0], b[1]) + radius <= b[2]), None)
        if bulk:                                    # same rows as the direct query (row order aside)
            m = np.flatnonzero(_sep(bulk[6], bulk[7], ra, dec) <= radius)
            txt = "\n".join([bulk[4]] + [bulk[5][i] for i in m]) + "\n"
        else:
            txt = _gaia_query(_circle(ra, dec, radius), gmax)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(txt)
        os.replace(tmp, path)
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


def star_calibration(h1, d, wcs, mid, ra, dec):
    """Gaia stars (G 17-20.3, unsaturated) near (ra, dec) on this CCD: median WCS offset (measured -
    Gaia) ["], PSF sigma [px] and aperture correction."""
    G = gaia_stars(ra, dec)
    yr = 2016.0 + (mid - 57388.5) / 365.25
    gra = G["ra"] + np.nan_to_num(G["pmra"]) * (yr - 2016) / 3.6e6 / np.cos(np.radians(G["dec"]))
    gde = G["dec"] + np.nan_to_num(G["pmdec"]) * (yr - 2016) / 3.6e6
    if not len(gra):
        return dict(n=0)
    x, y = wcs.world2pix(gra, gde)
    sat = h1.get("SATURATE", 40000)
    rows = []
    for k in range(len(gra)):
        if not 17.0 <= G["g"][k] <= 20.3:
            continue
        st, o = stamp(d, x[k], y[k], 12)
        if st is None or st.max() > 0.7 * sat or not np.isfinite(st).all():
            continue
        bg, sg = background(st, 8)
        im = st - bg
        p, e, _ = gauss_fit(im, x[k] - o[0], y[k] - o[1], 2.0, sg, free_s=True, R=7)
        if not (0.8 < p[3] < 6 and p[0] > 30 * sg * p[3] and e[1] < 0.1):
            continue
        yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
        ap = im[np.hypot(xx - p[1], yy - p[2]) <= 3 * 2.355 * p[3]].sum()
        r_, d_ = wcs.pix2world(p[1] + o[0], p[2] + o[1])
        rows.append((((r_ - gra[k] + 180) % 360 - 180) * np.cos(np.radians(gde[k])) * 3600, (d_ - gde[k]) * 3600, p[3], ap / p[0]))
    r = np.array(rows, float).reshape(-1, 4)
    if len(r) < 3:
        return dict(n=len(r))
    return dict(n=len(r), dra=float(np.median(r[:, 0])), ddec=float(np.median(r[:, 1])), s=float(np.median(r[:, 2])),
                apc=float(np.median(r[:, 3])))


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
    yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
    rr, dd = w.pix2world(xx.ravel() + o[0], yy.ravel() + o[1])
    off = np.c_[((rr - a0 + 180) % 360 - 180) * np.cos(np.radians(d0)) * 3600, (dd - d0) * 3600]
    dm = np.sqrt(np.einsum("ij,jk,ik->i", off, Ci, off)).reshape(im.shape)
    mf = gaussian_filter(im, s)
    mf[dm > 3] = -np.inf
    yi, xi = np.unravel_index(np.argmax(mf), mf.shape)
    pf, ef, c2 = gauss_fit(im, xi, yi, s, sg)
    pfs, _, _ = gauss_fit(im, pf[1], pf[2], s, sg, free_s=True)
    f1, e1 = psf_flux(im, pf[1], pf[2], s, sg)
    ra_raw, dec_raw = (float(v) for v in w.pix2world(pf[1] + o[0], pf[2] + o[1]))
    ra, de = ra_raw, dec_raw
    if S.get("n", 0) >= 3:
        ra -= S["dra"] / 3600 / np.cos(np.radians(de))
        de -= S["ddec"] / 3600
    o_ = np.array([((ra - a0 + 180) % 360 - 180) * np.cos(np.radians(d0)) * 3600, (de - d0) * 3600])
    flux = pf[0] * S.get("apc", 1.0)
    zp = out["magzero"]
    out.update(x=float(pf[1] + o[0]), y=float(pf[2] + o[1]), ra=ra, dec=de, ra_raw=ra_raw, dec_raw=dec_raw,
               sx=float(ef[1] * PIX), sy=float(ef[2] * PIX), snr_fit=f1 / e1, flux=float(flux), chi2=c2,
               mag=float(zp - 2.5 * np.log10(flux)) if flux > 0 and zp else None,
               magerr=float(1.0857 * ef[0] / pf[0]) if pf[0] > 0 else None, s_ratio=float(pfs[3] / s),
               offset=o_.tolist(), dmah=float(np.sqrt(o_ @ np.linalg.inv(C) @ o_)), dmah_psf=float(np.sqrt(o_ @ Ci @ o_)))
    return out, (im, (px, py), (float(pf[1]), float(pf[2])))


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
