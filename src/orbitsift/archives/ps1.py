"""Pan-STARRS1 warps (single-exposure skycell images) from MAST, cut on the server (fitscut). PS1 is shallow
(5-sigma ~21.5-22 per warp): used only when the predicted V is <= 23.5, and its single exposures give points
only when V <= 22; fainter than that they only add to the shift-and-stack."""
import io

import numpy as np

from .. import net, orbit
from . import PAD, stale, write_cut

INSTRUMENTS = ("Pan-STARRS1",)
SITE = "F51"
PIX = 0.25
FITSCUT = "https://ps1images.stsci.edu/cgi-bin/fitscut.cgi"
V_POINTS, V_STACK = 22.0, 23.5


def exposures(rows, V=None):
    if V is None or V > V_STACK:
        return []
    out = {}
    for r in rows:
        if r["Telescope/Instrument"] in INSTRUMENTS and ".wrp." in r["Image"]:
            x = out.setdefault(r["Image"].split(".wrp.")[1], dict(archive="ps1", id=r["Image"].split(".wrp.")[1], mjd=float(r["MJD"]),
                                                                  exptime=float(r["Exptime"]), filt=r["Filter"], inst="GPC1", site=SITE,
                                                                  points=V <= V_POINTS, cells=[]))
            if r["Image"] not in x["cells"]:                           # one exposure, several skycells
                x["cells"].append(r["Image"])
    return list(out.values())


def fetch(exp, pos, outdir):
    net.require("cutouts")                  # the cutout box gives the target's position to ~2'
    return [p for c in sorted(exp["cells"]) for p in _cell(c, exp, pos, outdir)]


def _cell(cell, exp, pos, outdir):
    from astropy.io import fits
    from astropy.time import Time
    path = outdir / f"ps1_{cell.split('skycell.')[-1]}.fits.fz"
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    if stale(path, ra, dec, PAD / PIX):
        a0 = orbit.centre_ra(ra, np.median)
        dx = ((ra - a0 + 180) % 360 - 180) * np.cos(np.radians(dec)) * 3600
        x0, x1, y0, y1 = dx.min(), dx.max(), dec.min() * 3600, dec.max() * 3600
        c_ra = a0 + (x0 + x1) / 2 / 3600 / np.cos(np.radians((y0 + y1) / 7200))
        size = int(min(6000, (max(x1 - x0, y1 - y0) + 2 * PAD) / PIX))
        p = cell.split(".")
        red = f"/rings.v3.skycell/{p[3]}/{p[4]}/{cell}.fits"
        b = net.fetch(f"{FITSCUT}?red={red}&ra={c_ra % 360:.6f}&dec={(y0 + y1) / 7200:.6f}&size={size}&format=fits", timeout=600)
        with fits.open(io.BytesIO(b)) as f:
            h = f[0].header
            if not np.isfinite(f[0].data).any():
                return []
            t = Time(float(h["MJD-OBS"]), format="mjd", scale="tai" if h.get("TIMESYS", "UTC").strip() == "TAI" else "utc")
            mid = t.utc.mjd + float(h["EXPTIME"]) / 2 / 86400
            write_cut(path, f[0].data, h, mid, h["EXPTIME"], str(h.get("FPA.FILTER", exp["filt"]))[:1], SITE, "GPC1", cell,
                      saturate=float(h.get("CELL.SATURATION", 40000)))
    return [path]
