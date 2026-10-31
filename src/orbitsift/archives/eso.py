"""ESO archive: raw VST/OmegaCAM exposures (public raw frames, anonymous download). The raw file (~250 MB) goes
to a temporary directory; each CCD holding the clones is overscan-subtracted, trimmed and cut, then the raw file
is deleted. No flat field (it would need calibration frames): the local background of the measurement absorbs
the large-scale part, pixel-to-pixel response is left in the noise."""
import tempfile

import numpy as np

from .. import config, net
from . import PAD, box, cache, cached_json, write_cut

INSTRUMENTS = ("ESO-VST/OMEGACAM",)
SITE = "309"
PIX = 0.214
URL = "https://dataportal.eso.org/dataportal_new/file/"
DATA, OVERSCAN = (slice(0, 4100), slice(48, 2096)), (slice(0, 4100), slice(2100, 2144))   # raw CCD layout (2144 x 4200)


def exposures(rows, V=None):
    out = {}
    for r in rows:
        if r["Telescope/Instrument"] in INSTRUMENTS and r["Image"].startswith("OMEGA.") and float(r["Exptime"]) >= 30:
            out.setdefault(r["Image"], dict(archive="eso", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=r["Filter"].split("_")[0].lower(), inst="OmegaCAM", site=SITE))
    return list(out.values())


def fetch(exp, pos, outdir):
    from astropy.io import fits
    from astropy.wcs import WCS

    def cut():
        names = []
        with tempfile.TemporaryDirectory(dir=config.cache_dir()) as tmp:
            raw = f"{tmp}/raw.fits"
            with open(raw, "wb") as f:
                f.write(net.fetch(URL + exp["id"], timeout=3000))
            with fits.open(raw) as F:
                h0 = F[0].header
                mid = float(h0["MJD-OBS"]) + float(h0["EXPTIME"]) / 2 / 86400
                ra, dec = pos(mid, SITE)
                for e in F[1:]:
                    if e.data is None or "CRVAL1" not in e.header:
                        continue
                    h = e.header.copy()
                    h["CRPIX1"] = float(h["CRPIX1"]) - DATA[1].start
                    b = box(WCS(h, naxis=2), 2048, 4100, ra, dec, PAD / PIX)
                    if b is None:
                        continue
                    a = e.data.astype(np.float32)
                    ov = np.median(a[OVERSCAN], axis=1)[:, None]
                    img = (a[DATA] - ov)[b[1]:b[3], b[0]:b[2]]
                    chip = str(h.get("EXTNAME", len(names))).split("#")[-1]
                    name = f"vst_{exp['id'][6:].replace(':', '').replace('-', '')}_{chip}.fits.fz"
                    write_cut(outdir / name, img, h, mid, h0["EXPTIME"], exp["filt"], SITE, "OmegaCAM", f"{exp['id']}[{chip}]",
                              b[0], b[1], saturate=60000.0 - float(np.median(ov)))
                    names.append(name)
        return names
    return [outdir / n for n in cached_json(cache("eso", exp["id"].replace(":", "") + ".json"), cut)]
