"""CADC: CFHT MegaCam images (Elixir-processed 'p' files, public), cut on the server per CCD."""
import io
import urllib.parse

import numpy as np

from .. import net
from . import PAD, box, cache, stale, write_cut

INSTRUMENTS = ("CFHT/MegaCam",)
BASE = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/"
SITE = "568"
PIX = 0.187


def exposures(rows, V=None):
    """Broad-band MegaCam rows (u g r i z, gri) of >= 30 s."""
    out = {}
    for r in rows:
        f = r["Filter"]
        if r["Telescope/Instrument"] in INSTRUMENTS and f[:1].lower() in "ugriz" and "CAHK" not in f.upper() and float(r["Exptime"]) >= 30:
            out.setdefault(r["Image"], dict(archive="cadc", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=f.split(".")[0].lower(), inst="MegaCam", site=SITE))
    return list(out.values())


def headers(oid):
    """Primary + extension headers of a MegaCam file (one small request, cached)."""
    from astropy.io.fits import Header
    p = cache("cfht", f"{oid}.hdr")
    if not p.exists():
        net.save(p, net.fetch(f"{BASE}{oid}.fits.fz?fhead=true", timeout=300))
    out, cur = [], []
    for card in p.read_bytes().decode("latin-1").split("\n"):
        if card.startswith("END") and not card[3:].strip():
            out.append(Header.fromstring("\n".join(cur), sep="\n"))
            cur = []
        elif card.strip() and not card.startswith(("COMMENT", "HISTORY")):
            cur.append(card)
    return out


def fetch(exp, pos, outdir):
    net.require("cutouts")                  # the cutout box gives the target's position to ~2'
    from astropy.io import fits
    from astropy.wcs import WCS
    H = headers(exp["id"])
    h0 = H[0] if "MJD-OBS" in H[0] else H[1]
    mid = float(h0["MJD-OBS"]) + float(h0["EXPTIME"]) / 2 / 86400
    ra, dec = pos(mid, SITE)
    paths = []
    for n, h in enumerate(H[1:], 1):
        if "CRVAL1" not in h:
            continue
        nx, ny = int(h.get("ZNAXIS1", h.get("NAXIS1"))), int(h.get("ZNAXIS2", h.get("NAXIS2")))
        hw = h.copy()
        hw["NAXIS"], hw["NAXIS1"], hw["NAXIS2"] = 2, nx, ny
        b = box(WCS(hw), nx, ny, ra, dec, PAD / PIX)
        if b is None:
            continue
        path = outdir / f"cfht_{exp['id']}_{n:02d}.fits.fz"
        if stale(path, ra, dec, PAD / PIX):
            cut = urllib.parse.quote(f"[{n}][{b[0] + 1}:{b[2]},{b[1] + 1}:{b[3]}]")
            with fits.open(io.BytesIO(net.fetch(f"{BASE}{exp['id']}.fits.fz?cutout={cut}", timeout=600))) as f:
                e = next(x for x in f if x.data is not None)          # the server shifts CRPIX to the cut
                write_cut(path, e.data.astype(np.float32), e.header, mid, h0["EXPTIME"], exp["filt"], SITE, "MegaCam",
                          f"{exp['id']}[{n}]", saturate=float(h.get("SATURATE", 65000)))
        paths.append(path)
    return paths

