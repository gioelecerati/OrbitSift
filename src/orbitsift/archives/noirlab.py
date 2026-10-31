"""NOIRLab Astro Data Archive: DECam Community Pipeline CCDs (instcal), public ones only; the CCD is downloaded,
cut and deleted (the archive has no cutout service)."""
import math
import tempfile

import numpy as np

from .. import config, images
from . import PAD, box, cache, cached_json, write_cut

INSTRUMENTS = ("CTIO-4m/DECam",)
SITE = "W84"


def exposures(rows, V=None):
    out = {}
    for r in rows:
        img = r["Image"].split()[0]
        if r["Telescope/Instrument"] in INSTRUMENTS and img.startswith("c4d_") and float(r["Exptime"]) >= 30:
            out.setdefault(img[:17], dict(archive="noirlab", id=img[:17], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                          filt=r["Filter"], inst="DECam", site=SITE))
    return list(out.values())


def ccds(exp, ra, dec):
    """Public instcal HDUs of the exposure that hold any of the positions (one per CCD, reprocessed ls9 version first)."""
    def find():
        a0, d0 = float(np.median(ra)), float(np.median(dec))
        r = float(np.max(images._sep(ra, dec, a0, d0)))
        recs = images.archive_hdus(round(a0, 1), round(d0, 1), math.ceil((r + 0.25) * 10) / 10)   # rounded: one search per field
        today = str(np.datetime64("today"))
        best = {}
        for x in recs:
            name = x["archive_filename"].split("/")[-1]
            if not name.startswith(exp["id"]) or x.get("ra_center") is None or x.get("file_release_date", "9999")[:10] > today:
                continue
            dx = ((ra - x["ra_center"] + 180) % 360 - 180) * np.cos(np.radians(dec))
            if not ((np.abs(dx) < images.CCD_HALF[0]) & (np.abs(dec - x["dec_center"]) < images.CCD_HALF[1])).any():
                continue
            k, rank = x["hdu_idx"], ("ls9" in name, name)
            if k not in best or rank > best[k][0]:
                best[k] = rank, {c: x[c] for c in ("archive_filename", "hdu_idx", "md5sum", "file_dateobs", "filter", "exposure", "proposal")}
        best = {k: v for k, (_, v) in best.items()}
        return sorted(best.values(), key=lambda x: x["hdu_idx"])
    return cached_json(cache("noirlab", exp["id"] + ".json"), find)


def fetch(exp, pos, outdir):
    from astropy.io import fits
    from astropy.wcs import WCS
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    paths = []
    for rec in ccds(exp, ra, dec):
        path = outdir / f"{exp['id']}_{rec['hdu_idx']}.fits.fz"
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=config.cache_dir()) as tmp:
                with fits.open(images.retrieve(rec, tmp)) as f:
                    h0, e = f[0].header, next(x for x in f[1:] if x.data is not None)
                    mid = float(h0["MJD-OBS"]) + float(h0["EXPTIME"]) / 2 / 86400
                    b = box(WCS(e.header), e.data.shape[1], e.data.shape[0], *pos(mid, SITE), PAD / images.PIX)
                    if b is None:
                        continue
                    write_cut(path, e.data[b[1]:b[3], b[0]:b[2]], e.header, mid, h0["EXPTIME"], str(h0.get("FILTER", "")).split()[0],
                              SITE, "DECam", rec["archive_filename"].split("/")[-1], b[0], b[1],
                              saturate=float(e.header.get("SATURATE", h0.get("SATURATE", 40000))))
        paths.append(path)
    return paths
