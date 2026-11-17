"""Image archives for ``extend``: one small module per archive, all with the same three names.

    INSTRUMENTS            SSOIS 'Telescope/Instrument' values the module handles
    exposures(rows, V)     SSOIS rows of those instruments (predicted V of the object) -> [exposure dict]:
                           archive, id, mjd (UTC, approximate), exptime, filt, inst, site (MPC code). An exposure
                           with a "listed" text cannot be downloaded anonymously: it is only reported, with how to get it.
    fetch(exp, pos, outdir) -> [path]: cutouts of the CCDs where the orbit clones fall; pos(mjd, site) -> (ra, dec)
                           arrays of the clone positions. Cutouts are written by ``write_cut``.

The exposures themselves come from one CADC SSOIS search per orbit clone (``ssois``), which sends orbital
elements only, never observations. Downloads are cached; full CCDs go to a temporary directory and are
deleted once cut.
"""
import gzip
import hashlib
import json
import os
import urllib.parse
from pathlib import Path

import numpy as np

from .. import config, net

SSOIS = "https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/cadcbin/ssos/ssosclf.pl"
NAMES = ("cadc", "noirlab", "eso", "ps1", "sdss", "smoka", "ing", "listing")
COLUMNS = ("Image", "Ext", "MJD", "Filter", "Exptime", "Telescope/Instrument")   # kept from SSOIS rows of these archives
PAD = 130.0          # arcsec around the clone cloud kept in a cutout (the control tracks are 60-120" away)


def connectors(names):
    """name -> module for the given archive names (see NAMES)."""
    import importlib
    return {n: importlib.import_module(f".{n}", __name__) for n in names}


def cache(*parts):
    p = config.cache_dir().joinpath("extend", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def cached_json(path, make):
    """JSON in ``path`` (gzipped if it ends in .gz), made by make() the first time."""
    path = Path(path)
    z = path.suffix == ".gz"
    if not path.exists():
        b = json.dumps(make()).encode()
        net.save(path, gzip.compress(b, mtime=0) if z else b)
    b = path.read_bytes()
    return json.loads(gzip.decompress(b) if z else b)


def ssois_query(el, epoch, start, end):
    """URL and cache file of ``ssois``."""
    q = [("lang", "en"), ("search", "orbel"), ("epoch", epoch)] + [
        (k, f"{el[n]:.7f}") for k, n in (("a", "a"), ("e", "e"), ("i", "i"), ("longi", "node"), ("peri", "peri"), ("anom", "M"))] + [
        ("epoch1", start.replace("-", " ")), ("epoch2", end.replace("-", " ")), ("eellipse", ""), ("eunits", "arcseconds"),
        ("extres", "yes"), ("xyres", "yes"), ("format", "tsv")]
    url = f"{SSOIS}?{urllib.parse.urlencode(q)}"
    return url, cache("ssois", hashlib.sha256(url.encode()).hexdigest()[:24] + ".json.gz")


def ssois_guard(allow):
    """Raise unless SSOIS may be used: it receives the object's orbital elements, so designated objects only."""
    if not (allow or net.exact()):
        raise net.OutboundBlocked("SSOIS would receive the orbital elements: give a local exposure table (extend.run "
                                  "exposures=..., orbitsift extend --exposures) or, for a DESIGNATED object only, pass "
                                  "allow_ssois=True / --allow-ssois (or set ORBITSIFT_OUTBOUND=exact)")


def ssois(el, epoch, start, end, allow=False):
    """SSOIS 'orbel' search: images that may hold an object with these heliocentric ecliptic J2000 elements
    (dict a, e, i, node, peri, M at ``epoch``, 'YYYY-MM-DD' at 0h TT) between two ISO dates -> list of row dicts
    (COLUMNS, rows of instruments some connector handles). Only the six elements are sent, and only with ``allow``
    (designated objects; see ``ssois_guard``). Cached."""
    url, path = ssois_query(el, epoch, start, end)
    if not path.exists():
        ssois_guard(allow)

    def get():
        txt = net.fetch(url, timeout=900).decode(errors="replace")
        if not txt.startswith("Image"):
            raise net.ServiceError("SSOIS: " + txt[:300])
        L = txt.strip().split("\n")
        head = L[0].split("\t")
        known = {i for m in connectors(NAMES).values() for i in m.INSTRUMENTS}
        rows = [dict(zip(head, x.split("\t"))) for x in L[1:]]
        return [{k: r[k] for k in COLUMNS} for r in rows if r.get("Telescope/Instrument") in known]
    return cached_json(path, get)


def box(w, nx, ny, ra, dec, pad):
    """Pixel box (x0, y0, x1, y1) of the positions (ra, dec) on an image (astropy WCS w, nx x ny) plus pad [px],
    clipped to the image; None if no position is within pad of it."""
    x, y = w.all_world2pix(np.asarray(ra, float), np.asarray(dec, float), 0, quiet=True)
    m = np.isfinite(x) & np.isfinite(y) & (x > -pad) & (x < nx + pad) & (y > -pad) & (y < ny + pad)
    if not m.any():
        return None
    x, y = x[m], y[m]
    b = (int(max(0, x.min() - pad)), int(max(0, y.min() - pad)), int(min(nx, x.max() + pad + 1)), int(min(ny, y.max() + pad + 1)))
    return b if b[2] - b[0] > 20 and b[3] - b[1] > 20 else None


def stale(path, ra, dec, pad):
    """True if a cached cut is missing or none of these positions is within ``pad`` px of it (the PAD it was cut with):
    cuts are boxed around one object's clones and named by exposure (+ CCD), so another object on the same exposure,
    or a moved cloud, must cut again."""
    path = Path(path)
    if not path.exists():
        return True
    from astropy.io import fits
    from astropy.wcs import WCS
    h = fits.getheader(path, 1)
    return box(WCS(h), int(h.get("ZNAXIS1", h.get("NAXIS1"))), int(h.get("ZNAXIS2", h.get("NAXIS2"))), ra, dec, pad) is None


def section(s):
    """IRAF section '[x0:x1,y0:y1]' (1-based, inclusive) -> numpy slices (rows, columns)."""
    (x0, x1), (y0, y1) = (sorted(int(v) for v in p.split(":")) for p in s.strip("[] ").split(","))
    return slice(y0 - 1, y1), slice(x0 - 1, x1)


def raw_amp(data, h, bias=None, data_sec=None):
    """A raw amplifier/CCD: overscan (row medians of BIASSEC) subtracted, trimmed to DATASEC; the header WCS is shifted to
    the trimmed origin. No flat field: the measurement's local background absorbs large scales -> (image, header, level)."""
    a = np.asarray(data, np.float32)
    bs, ds = section(bias or h["BIASSEC"]), section(data_sec or h["DATASEC"])
    ov = np.median(a[ds[0], bs[1]], axis=1)[:, None]
    h = h.copy()
    h["CRPIX1"], h["CRPIX2"] = float(h["CRPIX1"]) - ds[1].start, float(h["CRPIX2"]) - ds[0].start
    return a[ds] - ov, h, float(np.median(ov))


def tan_header(h):
    """A header astropy can read, RA first: IRAF ZPX (old NOIRLab Mosaic) becomes ZPN with the same radial polynomial (projp0..9;
    the small lngcor/latcor surfaces are dropped), TNX becomes TAN (its polynomial dropped). What is left is smooth and the
    Gaia-tied affine correction of the cut absorbs it locally."""
    import re
    h = h.copy()
    wat = "".join(str(h[k]) for k in sorted(k for k in h if k.startswith("WAT2_"))).replace(" ", "")
    for k in ("CTYPE1", "CTYPE2"):
        v = str(h.get(k, ""))
        if v[5:8] == "ZPX":
            h[k] = v[:5] + "ZPN"
        elif v[5:8] == "TNX":
            h[k] = v[:5] + "TAN"
    if str(h.get("CTYPE2", ""))[5:8] == "ZPN":
        for n, v in re.findall(r"projp(\d)=([-+.\dEe]+)", wat):
            h[f"PV2_{n}"] = float(v)
    for k in [k for k in h if k.startswith("WAT")]:
        del h[k]
    if str(h.get("CTYPE1", "")).startswith("DEC"):                    # raw 90prime: world axes swapped (rows of CD)
        for a, b in (("CTYPE1", "CTYPE2"), ("CRVAL1", "CRVAL2"), ("CD1_1", "CD2_1"), ("CD1_2", "CD2_2")):
            h[a], h[b] = h.get(b, 0.0), h.get(a, 0.0)
    return h


def gaia_wcs(img, ra0, dec0, pix, mid, radius, angles=np.arange(-3, 3.1, 0.5)):
    """TAN WCS header of a raw image with no sky WCS (pointing ra0, dec0 somewhere within ``radius`` deg of it, pixel
    scale ``pix`` ["] known), solved on Gaia DR3: the brightest peaks are matched to Gaia G < 19 for the 8 axis
    orientations x small rotations (histogram of pixel offsets), then a linear fit of the matched pairs. None if
    fewer than 8 stars match."""
    from scipy import ndimage
    from astropy.io import fits
    from .. import extend
    d = np.nan_to_num(np.asarray(img, float))
    d = d - ndimage.median_filter(d[::8, ::8], 9).repeat(8, 0).repeat(8, 1)[:d.shape[0], :d.shape[1]]
    sig = 1.4826 * np.median(np.abs(d - np.median(d)))
    sm = ndimage.gaussian_filter(d, 2)
    yy, xx = np.nonzero((sm == ndimage.maximum_filter(sm, 11)) & (sm > 5 * sig) & (d < 0.8 * d.max()))
    o = np.argsort(-sm[yy, xx])[:150]
    px = np.c_[xx[o], yy[o]].astype(float)
    gra, gde, g = extend._gaia(ra0, dec0, radius, mid)
    k = np.argsort(np.where(np.isfinite(g), g, 99))[:600]
    gra, gde = gra[k], gde[k]
    c = np.cos(np.radians(dec0))
    xi, eta = ((gra - ra0 + 180) % 360 - 180) * c * 3600 / pix, (gde - dec0) * 3600 / pix   # flat sky: refined below
    best = (0,)
    for flip in (1, -1):
        for base in (0, 90, 180, 270):
            for a in angles:
                t = np.radians(base + a)
                R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([flip, 1])
                q = np.c_[xi, eta] @ R.T
                dx, dy = (px[:, None, 0] - q[None, :, 0]).ravel(), (px[:, None, 1] - q[None, :, 1]).ravel()
                lim = 3600 * radius / pix + max(d.shape)
                H, xe, ye = np.histogram2d(dx, dy, bins=int(2 * lim / 20), range=[[-lim, lim], [-lim, lim]])
                i, j = np.unravel_index(H.argmax(), H.shape)
                if H[i, j] > best[0]:
                    best = (H[i, j], R, xe[i] + 10, ye[j] + 10)
    if best[0] < 10:
        return None
    _, R, ox, oy = best
    q = np.c_[xi, eta] @ R.T + [ox, oy]
    dd = np.hypot(px[:, None, 0] - q[None, :, 0], px[:, None, 1] - q[None, :, 1])
    for tol in (20.0, 6.0, 2.0):
        i, j = np.nonzero((dd < tol) & (dd == dd.min(1, keepdims=True)))
        if len(i) < 8:
            return None
        A = np.c_[np.ones(len(i)), px[i]]
        h = fits.Header()
        h["CTYPE1"], h["CTYPE2"], h["CRVAL1"], h["CRVAL2"] = "RA---TAN", "DEC--TAN", float(gra[j].mean()), float(gde[j].mean())
        # tangent-plane coordinates of the matched Gaia stars about CRVAL, as a linear function of pixel
        from astropy.wcs import WCS
        w0 = WCS(h)
        w0.wcs.crpix, w0.wcs.cd = [1, 1], np.eye(2) / 3600
        u, v = w0.all_world2pix(gra[j], gde[j], 0)
        cu, cv = np.linalg.lstsq(A, u, rcond=None)[0], np.linalg.lstsq(A, v, rcond=None)[0]
        CD = np.array([cu[1:], cv[1:]]) / 3600
        crpix = np.linalg.solve(CD * 3600, -np.array([cu[0], cv[0]]))
        h["CRPIX1"], h["CRPIX2"] = float(crpix[0] + 1), float(crpix[1] + 1)
        h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = (float(x) for x in CD.ravel())
        w = WCS(h)
        gx, gy = w.all_world2pix(gra, gde, 0)
        dd = np.hypot(px[:, None, 0] - gx[None, :], px[:, None, 1] - gy[None, :])
    h["WCSNMAT"] = len(i)
    return h


def write_cut(path, data, header, mid, exptime, filt, site, inst, origin, x0=0, y0=0, saturate=None):
    """A cutout as a tile-compressed FITS file (RICE, noise-quantised at 1/2 of the background sigma): primary
    header with MJD-MID (UTC), EXPTIME, FILTER, SITE, INSTRUME, ORIGFILE; image in HDU 1 with the WCS of ``header``
    shifted by the cut origin (x0, y0)."""
    from astropy.io import fits
    skip = ("SIMPLE", "XTENSION", "BITPIX", "NAXIS", "PCOUNT", "GCOUNT", "EXTEND", "BSCALE", "BZERO", "CHECKSUM", "DATASUM",
            "COMMENT", "HISTORY", "")
    h = fits.Header([c for c in header.cards if not c.keyword.startswith(("Z", "TTYPE", "TFORM", "NAXIS")) and c.keyword not in skip])
    h["CRPIX1"] = float(header["CRPIX1"]) - x0
    h["CRPIX2"] = float(header["CRPIX2"]) - y0
    if saturate is not None:
        h["SATURATE"] = float(saturate)
    p0 = fits.Header()
    for k, v in (("MJD-MID", float(mid)), ("EXPTIME", float(exptime)), ("FILTER", str(filt)), ("SITE", str(site)),
                 ("INSTRUME", str(inst)), ("ORIGFILE", str(origin)[:68])):
        p0[k] = v
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    fits.HDUList([fits.PrimaryHDU(header=p0), fits.CompImageHDU(np.asarray(data, np.float32), header=h, compression_type="RICE_1",
                                                                quantize_level=2.0, dither_seed=1)]).writeto(tmp, overwrite=True)
    os.replace(tmp, path)
    return path
