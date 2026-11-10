"""ESO archive: raw VST/OmegaCAM exposures (public raw frames, anonymous download). The raw file (~250 MB) goes
to a temporary directory; each CCD holding the clones is overscan-subtracted, trimmed and cut, then the raw file
is deleted. No flat field (it would need calibration frames): the local background of the measurement absorbs
the large-scale part, pixel-to-pixel response is left in the noise.

Older ESO imagers (VLT/VIMOS imaging, 2.2m/WFI, NTT/EMMI), raw frames too: overscan, then the night's bias and flat
(median of up to 3 public frames each, nearest in time, same filter; from the ESO raw archive), then the WCS: VIMOS has a
TAN header, WFI and EMMI have none and are solved on Gaia (``gaia_wcs``)."""
import tempfile

import numpy as np

from .. import config, net
from . import PAD, box, cache, cached_json, stale, write_cut

# SSOIS name -> (short name, MPC site, pixel ["] for 15 um pixels unbinned, field radius [deg] for the Gaia solve, TAP instrument prefix)
OTHER = {"ESO-VLT/VIMOS": ("VIMOS", "309", 0.205, 0.2, "VIMOS"), "ESO-LaSilla_2.2m/WFI": ("WFI", "809", 0.238, 0.35, "WFI"),
         "ESO-NTT/EMMI": ("EMMI", "809", 0.166, 0.15, "EMMI")}
INSTRUMENTS = ("ESO-VST/OMEGACAM",) + tuple(OTHER)
SITE = "309"
TAP = "https://archive.eso.org/tap_obs/sync"
OTHER_TAP = {v[0]: v[4] for v in OTHER.values()}
PIX = 0.214
URL = "https://dataportal.eso.org/dataportal_new/file/"
DATA, OVERSCAN = (slice(0, 4100), slice(48, 2096)), (slice(0, 4100), slice(2100, 2144))   # raw CCD layout (2144 x 4200)


def exposures(rows, V=None):
    out = {}
    for r in rows:
        if r["Telescope/Instrument"] in INSTRUMENTS and r["Image"].startswith("OMEGA.") and float(r["Exptime"]) >= 30:
            out.setdefault(r["Image"], dict(archive="eso", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=r["Filter"].split("_")[0].lower(), inst="OmegaCAM", site=SITE))
        elif r["Telescope/Instrument"] in OTHER and float(r["Exptime"]) >= 30:
            short, site = OTHER[r["Telescope/Instrument"]][:2]
            x = out.setdefault((short, round(float(r["MJD"]), 4)), dict(archive="eso", id=r["Image"], mjd=float(r["MJD"]),
                                                                        exptime=float(r["Exptime"]), filt=r["Filter"], inst=short,
                                                                        site=site, files=[]))
            if r["Image"] not in x["files"]:                             # VIMOS: one file per quadrant, ms apart
                x["files"].append(r["Image"])
    return list(out.values())


def tap(q):
    import csv
    import io
    import urllib.parse
    b = net.fetch(TAP, urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q)).encode(), timeout=600)
    return list(csv.DictReader(io.StringIO(b.decode())))


def raw_file(dp_id, tmp):
    """A raw ESO frame downloaded to ``tmp`` (Unix-compressed .Z ones are expanded with gzip) -> path."""
    import subprocess
    b = net.fetch(URL + dp_id, timeout=3000)
    path = f"{tmp}/{dp_id.replace(':', '')}.fits"
    if b[:2] == b"\x1f\x9d":
        b = subprocess.run(["gzip", "-dc"], input=b, capture_output=True, check=True).stdout
    with open(path, "wb") as f:
        f.write(b)
    return path


def trimmed(e):
    """Overscan-subtracted, trimmed image of a raw ESO HDU (1 or 2 read-out amplifiers side by side, ESO DET OUTi keys)
    -> (image, x0 of the data in the raw array, saturation)."""
    h, a = e.header, e.data.astype(np.float32)
    k = lambda i, n: int(h.get(f"HIERARCH ESO DET OUT{i} {n}", 0))
    outs = [i for i in (1, 2, 3, 4) if f"HIERARCH ESO DET OUT{i} NX" in h]
    if not any(k(i, "PRSCX") or k(i, "OVSCX") for i in outs):        # no over/prescan declared (old EMMI): the bias frame does it
        return a, 0, 65535.0
    W = a.shape[1]
    parts, lev = [], []
    for n, i in enumerate(outs[:2]):
        px, nx, ox, py, ny = k(i, "PRSCX"), k(i, "NX"), k(i, "OVSCX"), k(i, "PRSCY"), k(i, "NY")
        x0 = px if n == 0 else W - px - nx
        bias = (slice(2, px - 2) if px > 6 else slice(px + nx + 2, px + nx + ox - 2)) if n == 0 else \
            (slice(W - px + 2, W - 2) if px > 6 else slice(x0 - ox + 2, x0 - 2))
        ov = np.median(a[py:py + ny, bias], axis=1)[:, None]
        parts.append(a[py:py + ny, x0:x0 + nx] - ov)
        lev.append(float(np.median(ov)))
    x0 = k(outs[0], "PRSCX")
    return np.hstack(parts), x0, 65535.0 - max(lev)


def masters(exp, dp_id, ext, shape):
    """Bias and normalised flat of one HDU for the night of ``dp_id``: median of up to 3 public raw frames each, nearest
    in time (flats: same filter, twilight ones first; VIMOS: same quadrant). Cached. -> (bias, flat), either None when not found."""
    def make():
        import tempfile as tf
        from astropy.io import fits
        me = tap(f"SELECT filter_path, det_chip1id, mjd_obs, instrument FROM dbo.raw WHERE dp_id = '{dp_id}'")
        if not me:
            return {}
        m, filt, chip = float(me[0]["mjd_obs"]), me[0]["filter_path"], me[0]["det_chip1id"]
        q = (f"SELECT dp_id, dp_type, mjd_obs FROM dbo.raw WHERE instrument LIKE '{OTHER_TAP[exp['inst']]}%' AND dp_tech LIKE 'IMAGE%' "
             f"AND mjd_obs BETWEEN {m - 1} AND {m + 1} AND release_date < '{np.datetime64('today')}' "
             f"AND (dp_type LIKE 'BIAS%' OR (dp_type LIKE '%FLAT%' AND filter_path = '{filt}'))" + (f" AND det_chip1id = '{chip}'" if chip else ""))
        rows = tap(q)
        out = {}
        for kind in ("BIAS", "FLAT"):
            c = sorted((r for r in rows if kind in r["dp_type"]), key=lambda r: ("SKY" not in r["dp_type"], abs(float(r["mjd_obs"]) - m)))[:3]
            stack = []
            with tf.TemporaryDirectory(dir=config.cache_dir()) as tmp:
                for r in c:
                    with fits.open(raw_file(r["dp_id"], tmp)) as F:
                        hdus = [x for x in F if x.data is not None]
                        if len(hdus) > ext:
                            img = trimmed(hdus[ext])[0]
                            if img.shape == tuple(shape):
                                stack.append(img - out["BIAS"] if kind == "FLAT" and "BIAS" in out else img)
            if stack:
                s = np.median(stack, axis=0)
                if kind == "FLAT":
                    s = s / np.median(s)
                    s[s < 0.2] = np.nan
                out[kind] = s
        return out
    key = cache("eso", "cal", f"{exp['inst']}_{dp_id.replace(':', '')}_{ext}.npz")
    if not key.exists():
        np.savez_compressed(key, **make())
    z = np.load(key)
    return (z["BIAS"] if "BIAS" in z else None), (z["FLAT"] if "FLAT" in z else None)


def _fetch_other(exp, pos, outdir):
    from astropy.io import fits
    from astropy.wcs import WCS
    from . import gaia_wcs
    short, site, pix15, radius, _ = next(v for v in OTHER.values() if v[0] == exp["inst"])

    def cut(fid):
        names = []
        with tempfile.TemporaryDirectory(dir=config.cache_dir()) as tmp:
            with fits.open(raw_file(fid, tmp)) as F:
                h0 = F[0].header
                mid = float(h0["MJD-OBS"]) + float(h0["EXPTIME"]) / 2 / 86400
                ra, dec = pos(mid, site)
                pix = pix15 * float(h0.get("HIERARCH ESO DET CHIP1 PSZX", 15)) / 15 * int(h0.get("HIERARCH ESO DET WIN1 BINX", 1) or 1)
                for n, e in enumerate(x for x in F if x.data is not None):
                    img, x0, sat = trimmed(e)
                    if "RA" in str(e.header.get("CTYPE1", h0.get("CTYPE1", ""))) and "CD1_2" in (e.header if "CTYPE1" in e.header else h0):
                        hw = (e.header if "CTYPE1" in e.header else h0).copy()
                        hw["CRPIX1"] = float(hw["CRPIX1"]) - x0
                        hw["CRPIX2"] = float(hw["CRPIX2"]) - int(e.header.get("HIERARCH ESO DET OUT1 PRSCY", 0))
                    else:
                        hw = gaia_wcs(img, float(h0["RA"]), float(h0["DEC"]), pix, float(h0["MJD-OBS"]), radius)
                        if hw is None:
                            continue
                    w = WCS(hw, naxis=2)
                    b = box(w, img.shape[1], img.shape[0], ra, dec, PAD / pix)
                    if b is None:
                        continue
                    bias, flat = masters(exp, fid, n, img.shape)
                    img = img - bias if bias is not None else img
                    img = img / flat if flat is not None else img
                    name = f"{short.lower()}_{fid.split('.', 1)[1].replace(':', '').replace('-', '')}_{n}.fits.fz"
                    write_cut(outdir / name, img[b[1]:b[3], b[0]:b[2]], hw, mid, h0["EXPTIME"], exp["filt"], site, short,
                              f"{fid}[{n}]" + ("" if flat is not None else " noflat"), b[0], b[1], saturate=sat)
                    names.append(name)
        return names
    out = []
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, site)
    for fid in exp["files"]:
        key = cache("eso", fid.replace(":", "") + ".json")
        names = cached_json(key, lambda: cut(fid))
        if names and all(stale(outdir / n, ra, dec, PAD / pix15) for n in names):
            key.unlink()
            names = cached_json(key, lambda: cut(fid))
        out += [outdir / n for n in names]
    return out


def fetch(exp, pos, outdir):
    if exp["inst"] != "OmegaCAM":
        return _fetch_other(exp, pos, outdir)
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
    key = cache("eso", exp["id"].replace(":", "") + ".json")
    names = cached_json(key, cut)
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    if names and all(stale(outdir / n, ra, dec, PAD / PIX) for n in names):   # all deleted since, or another object's boxes: cut again
        key.unlink()
        names = cached_json(key, cut)
    return [outdir / n for n in names]
