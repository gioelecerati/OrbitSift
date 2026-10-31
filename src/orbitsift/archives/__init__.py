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
NAMES = ("cadc", "noirlab", "eso", "ps1", "listing")
COLUMNS = ("Image", "Ext", "MJD", "Filter", "Exptime", "Telescope/Instrument")   # kept from SSOIS rows of these archives
PAD = 130.0          # arcsec around the clone cloud kept in a cutout (the control tracks are 60-120" away)


def connectors(names):
    """name -> module for the given archive names (cadc, noirlab, eso, ps1, listing)."""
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
        tmp = path.with_suffix(".tmp")
        b = json.dumps(make()).encode()
        tmp.write_bytes(gzip.compress(b, mtime=0) if z else b)
        os.replace(tmp, path)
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


def ssois(el, epoch, start, end):
    """SSOIS 'orbel' search: images that may hold an object with these heliocentric ecliptic J2000 elements
    (dict a, e, i, node, peri, M at ``epoch``, 'YYYY-MM-DD' at 0h TT) between two ISO dates -> list of row dicts
    (COLUMNS, rows of instruments some connector handles). Only the six elements are sent. Cached."""
    url, path = ssois_query(el, epoch, start, end)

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
