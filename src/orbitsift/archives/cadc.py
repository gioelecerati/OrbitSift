"""CADC: CFHT MegaCam images (Elixir-processed 'p' files, public): cut on the server per CCD, or (by id) whole CCD
extensions by file name, cut here."""
import io
import urllib.parse

import numpy as np

from .. import expindex, net, orbit
from . import PAD, box, cache, stale, write_cut

INSTRUMENTS = ("CFHT/MegaCam",)
BASE = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/"
PIX = 0.187


def exposures(rows, V=None):
    """Broad-band MegaCam rows (u g r i z, gri) of >= 30 s."""
    out = {}
    for r in rows:
        f = r["Filter"]
        if r["Telescope/Instrument"] in INSTRUMENTS and f[:1].lower() in "ugriz" and "CAHK" not in f.upper() and float(r["Exptime"]) >= 30:
            out.setdefault(r["Image"], dict(archive="cadc", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=f.split(".")[0].lower(), inst="MegaCam", site=orbit.cfht_site(float(r["MJD"]) + float(r["Exptime"]) / 172800)))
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


def ccd_by_id(oid, n):
    """One whole extension of a MegaCam file, asked for by file name and extension number only (no pixel range, so
    nothing about a position); kept in <ccd_cache>/cfht (images.CCD_CACHE, else <cache>/extend/cfht/ccd)."""
    from pathlib import Path
    from .. import images
    p = (Path(images.CCD_CACHE) / "cfht" if images.CCD_CACHE else cache("cfht", "ccd", "x").parent) / f"{oid}_{n:02d}.fits.fz"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        net.save(p, net.fetch(f"{BASE}{oid}.fits.fz?cutout=%5B{n}%5D", timeout=900))
    return p


def fetch(exp, pos, outdir):
    """The CCDs of a MegaCam exposure that hold the positions, cut around them. ``exp['by_id']``: the whole extension is
    fetched by file name (``ccd_by_id``) and cut here; otherwise the cut is made by the server, which receives the box
    (``net.require('cutouts')``)."""
    by_id = exp.get("by_id")
    if not by_id:
        net.require("cutouts")              # the cutout box gives the target's position to ~2'
    from astropy.io import fits
    from astropy.wcs import WCS
    H = headers(exp["id"])
    hh = dict(H[1]) if len(H) > 1 else {}
    hh.update({k: v for k, v in H[0].items() if k})
    mid = expindex.mid_time(hh, "MegaCam")[0]       # shutter mid-time (MJD-OBS is the start of the observation)
    site = orbit.cfht_site(mid)                     # 568 before 2022-10-04, T14 from then
    ra, dec = pos(mid, site)
    paths = []
    for n, h in enumerate(H[1:], 1):
        if "CRVAL1" not in h:
            continue
        nx, ny = int(h.get("ZNAXIS1", h.get("NAXIS1"))), int(h.get("ZNAXIS2", h.get("NAXIS2")))
        hw = h.copy()
        hw["NAXIS"], hw["NAXIS1"], hw["NAXIS2"] = 2, nx, ny
        pad = exp.get("pad", PAD)
        if by_id:                                       # by id: only a CCD that holds a position is fetched
            x, y = WCS(hw).all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0, quiet=True)
            if not ((x >= 0) & (x < nx) & (y >= 0) & (y < ny)).any():
                continue
        b = box(WCS(hw), nx, ny, ra, dec, pad / PIX)
        path = outdir / f"cfht_{exp['id']}_{n:02d}.fits.fz"
        if stale(path, ra, dec, pad / PIX):
            if by_id:
                with fits.open(ccd_by_id(exp["id"], n)) as f:
                    e = next(x for x in f if x.data is not None)
                    write_cut(path, e.data[b[1]:b[3], b[0]:b[2]].astype(np.float32), e.header, mid, hh["EXPTIME"], exp["filt"],
                              site, "MegaCam", f"{exp['id']}[{n}]", b[0], b[1], saturate=float(h.get("SATURATE", 65000)))
            else:
                cut = urllib.parse.quote(f"[{n}][{b[0] + 1}:{b[2]},{b[1] + 1}:{b[3]}]")
                with fits.open(io.BytesIO(net.fetch(f"{BASE}{exp['id']}.fits.fz?cutout={cut}", timeout=600))) as f:
                    e = next(x for x in f if x.data is not None)          # the server shifts CRPIX to the cut
                    write_cut(path, e.data.astype(np.float32), e.header, mid, hh["EXPTIME"], exp["filt"], site, "MegaCam",
                              f"{exp['id']}[{n}]", saturate=float(h.get("SATURATE", 65000)))
        paths.append(path)
    return paths
