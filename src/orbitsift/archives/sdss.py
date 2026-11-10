"""SDSS imaging (DR17 corrected frames, Stripe 82 runs included) from the SAS: the frame (~3 MB, bzip2) is downloaded and
cut. Frames are calibrated (nanomaggies) and sky-subtracted, with a TAN-SIP header WCS. Drift scan: a frame row is
exposed ~54 s; the frame's TAI start + half that is used as mid-time (a TNO moves < 0.05" meanwhile). Shallow
(r 5-sigma ~22.2), so used like PS1: points only for V <= 22, stack only for V <= 23.5."""
import bz2
import io

import numpy as np

from .. import net
from . import PAD, box, stale, write_cut

INSTRUMENTS = ("SDSS",)
SITE = "645"
PIX = 0.396
SAS = "https://data.sdss.org/sas/dr17/eboss/photoObj/frames/301/"
V_POINTS, V_STACK = 22.0, 23.5


def exposures(rows, V=None):
    if V is None or V > V_STACK:
        return []
    out = {}
    for r in rows:
        if r["Telescope/Instrument"] in INSTRUMENTS and r["Image"].startswith("frame-") and r["Image"][6] in "ugriz":
            out.setdefault(r["Image"], dict(archive="sdss", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=r["Image"][6], inst="SDSS", site=SITE, points=V <= V_POINTS))
    return list(out.values())


def url(frame):
    """SAS URL of 'frame-r-005194-3-0236'."""
    _, _, run, camcol, _ = frame.split("-")
    return f"{SAS}{int(run)}/{camcol}/{frame}.fits.bz2"


def fetch(exp, pos, outdir):
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS
    path = outdir / f"sdss_{exp['id'][6:]}.fits.fz"
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    if stale(path, ra, dec, PAD / PIX):
        with fits.open(io.BytesIO(bz2.decompress(net.fetch(url(exp["id"]), timeout=600)))) as f:
            h, d = f[0].header, f[0].data
            mid = Time(float(h["TAI"]) / 86400, format="mjd", scale="tai").utc.mjd + float(h["EXPTIME"]) / 2 / 86400
            b = box(WCS(h), d.shape[1], d.shape[0], *pos(mid, SITE), PAD / PIX)
            if b is None:
                return []
            write_cut(path, d[b[1]:b[3], b[0]:b[2]], h, mid, float(h["EXPTIME"]), exp["filt"], SITE, "SDSS", exp["id"], b[0], b[1],
                      saturate=1e30)      # ponytail: no saturation level in nanomaggies; saturated stars are r < 14, Gaia fit rejects them
    return [path]
