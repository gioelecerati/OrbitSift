"""SMOKA (Subaru HSC and Suprime-Cam raw frames). Downloading needs a free account and a request by mail whose subject is
the account password, so it is never done here: ``request`` writes the mail bodies (frame ids + dates only; SMOKA id from
the argument or $SMOKA_ID, never a password) for the user to send. Once the files are in the SMOKA folder
($ORBITSIFT_SMOKA_DIR, default <cache>/smoka; FRAMEID.fits or .fits.gz, calibrations included), ``fetch`` reduces the CCDs
where the clones fall: per amplifier overscan (row median of the serial overscan, 31-row smoothed) and gain, then for HSC the
median of the BIAS and normalised median of the DOMEFLAT/SKYFLAT frames of the same DET-ID (and filter) found in the
folder; the amplifiers' data sections are joined (no overscan columns), the rough header WCS is refined on Gaia
(``gaia_refine``: scale, rotation, 1-2' offset) and ``extend.Frame`` ties the cut to Gaia.

The HSC CCDs to request are chosen from one public header of the shot (SMOKA info page, by frame id + date: no
coordinates are sent) and the focal-plane layout in hsc_geom.json, rotated to that header's CD matrix."""
import datetime
import gzip
import html
import json
import os
import re
import urllib.parse
from pathlib import Path

import numpy as np

from .. import config, net
from . import PAD, box, cache, cached_json, stale, write_cut

INSTRUMENTS = ("Subaru/HSC", "Subaru/SuprimeCam")
SITE = "T09"                 # Subaru Telescope (568 is the generic Maunakea code)
PIX = 0.168
SMOKA = "https://smoka.nao.ac.jp/"
GEOM = json.loads(Path(__file__).with_name("hsc_geom.json").read_text())


def folder():
    return Path(os.environ.get("ORBITSIFT_SMOKA_DIR") or config.cache_dir() / "smoka")


def local(fid):
    """The local file of a frame id, or None."""
    for ext in (".fits", ".fits.gz", ".fits.fz"):
        p = folder() / (fid + ext)
        if p.exists():
            return p
    return None


def utdate(mjd):
    return str(datetime.date(1858, 11, 17) + datetime.timedelta(days=int(np.floor(mjd))))


def frames(exp, slots=None):
    """Frame ids of an exposure: HSC slots '000'..'155' (visit + first digit, CCD 2 digits); Suprime-Cam the 10 CCDs."""
    if exp["inst"] == "HSC":
        e = int(exp["id"][4:10])
        return [f"HSCA{e + int(k[0]):06d}{k[1:]}" for k in (slots or sorted(GEOM))]
    return ["SUPA" + exp["id"][4:-1] + str(c) for c in range(10)]   # FRAMEID is SUPA..., the exposure id SUPE... (SMOKA drops SUPE requests)


def exposures(rows, V=None):
    out = {}
    for r in rows:
        ti = r["Telescope/Instrument"]
        if ti in INSTRUMENTS and float(r["Exptime"]) >= 30:
            inst = ti.split("/")[1]
            x = out.setdefault(r["Image"], dict(archive="smoka", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                                filt=r["Filter"], inst=inst, site=SITE, date=utdate(float(r["MJD"]))))
            if not any(local(f) for f in frames(x)):
                x["listed"] = ("SMOKA (free account): orbitsift.archives.smoka.request(...) writes the mail body; once the frames "
                               "are in the SMOKA folder, extend reduces them")
    return list(out.values())


def header(fid, date):
    """Public original header of a SMOKA frame (info page, by frame id + date), cached -> dict or {}."""
    def get():
        t = net.fetch(f"{SMOKA}info.jsp?{urllib.parse.urlencode(dict(frameid=fid, date_obs=date, i=0))}", timeout=120).decode(errors="replace")
        m = re.search(r"Original FITS Header.*?<pre[^>]*>(.*?)</pre>", t, re.S)
        h = {}
        for line in (html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).splitlines() if m else []):
            if len(line) > 9 and line[8] == "=":
                v = line[10:].split(" /")[0].strip()
                try:
                    v = float(v)
                except ValueError:
                    v = v.strip("'").strip()
                h[line[:8].strip()] = v
        return h
    return cached_json(cache("smoka", "hdr", f"{fid}_{date}.json"), get)


def slots(exp, pos, margin=30.0):
    """HSC CCD slots holding a clone (within margin" + 2.5% of the boresight distance, for the header's missing distortion),
    from the shot's header WCS and the focal-plane layout. None if no header could be read."""
    for k0 in ("000", "100", "012", "112", "020", "120"):
        h = header(frames(exp, [k0])[0], exp["date"])
        if h.get("CD1_1") is not None and int(h.get("DET-ID", -1)) == GEOM[k0]["det"]:
            break
    else:
        return None
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    cd = np.array([[h["CD1_1"], h["CD1_2"]], [h["CD2_1"], h["CD2_2"]]]) @ np.linalg.inv(np.array(GEOM[k0]["cd"]))
    a, d, a0, d0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, h["CRVAL1"], h["CRVAL2"]))
    c = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    std = np.degrees(np.vstack([np.cos(d) * np.sin(a - a0) / c, (np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0)) / c]))
    r = float(np.degrees(np.arccos(np.clip(c.max(), -1, 1)))) * 3600
    m = (margin + 0.025 * r) / PIX
    out = []
    for k, g in GEOM.items():
        x, y = np.linalg.solve(cd @ np.array(g["cd"]), std) + np.array(g["crpix"])[:, None]
        if ((x > 0.5 - m) & (x < g["nax"][0] + 0.5 + m) & (y > 0.5 - m) & (y < g["nax"][1] + 0.5 + m)).any():
            out.append(k)
    return sorted(out)


def search(date, typ, band=""):
    """SMOKA HSC catalogue by date and type only -> rows [FRAMEID, DATE_OBS, DATA_TYPE, FILTER, EXPTIME, ..., EXP_ID]."""
    body = (f"action=Search&instruments=HSC&obs_cat=Science+Observation&data_typ={typ}&obs_mod=IMAG&frameorshot=Frame&asciitable=Ascii"
            f"&coordsys=Equatorial&equinox=J2000&RadOrRec=radius&radius=10.0&frameid=&date_obs={date}&resolver=NONE&calib_typ=ALL"
            f"&fieldofview=off&diff=5000&from=0&orderby=FRAMEID&output_equinox=J2000&bandwidth_type=FILTER&prop_id=&dataset=&band={band}"
            "&dispcol=FRAMEID&dispcol=DATE_OBS&dispcol=DATA_TYPE&dispcol=FILTER&dispcol=EXPTIME&dispcol=RA2000&dispcol=DEC2000"
            "&dispcol=UT_START&dispcol=EXP_ID")
    t = net.fetch(SMOKA + "HSCsearch", body.encode(), timeout=300).decode(errors="replace")
    m = re.findall(r"<pre>(.*?)</pre>", t, re.S)
    return [x.split() for x in html.unescape(re.sub(r"<[^>]+>", "", m[-1])).strip().splitlines()[1:] if x.startswith("HSCA")] if m else []


def calibrations(date, band, used, n=3):
    """HSC calibration frame ids (n BIAS + n DOMEFLAT of ``band``, whole exposures nearest ``date`` within 30 d, only the slots
    in ``used``) -> [(frame id, date)]."""
    d0 = datetime.date.fromisoformat(date)
    out = []
    for typ, b in (("BIAS", ""), ("DOMEFLAT", band)):
        for win in (0, 7, 15, 30):
            rows = search(f"{d0 - datetime.timedelta(win)}..{d0 + datetime.timedelta(win)}", "FLAT" if typ == "DOMEFLAT" else typ, b)
            ex = {}
            for r in rows:
                if r[2] == typ:
                    ex.setdefault(r[8], []).append(r)
            ex = {e: v for e, v in ex.items() if len(v) >= 100}
            if len(ex) >= n:
                break
        for e in sorted(ex, key=lambda e: abs((datetime.date.fromisoformat(ex[e][0][1]) - d0).days))[:n]:
            base = min(int(r[0][4:10]) for r in ex[e])
            have = {f"{int(r[0][4:10]) - base}{r[0][10:]}": r for r in ex[e]}
            out += [(have[k][0], have[k][1]) for k in sorted(used) if k in have]
    return out


def request(exps, pos, smokaid=None, purpose="Research(solar system)", calib=True):
    """Mail bodies for SMOKA (to be sent by the user, subject = password): {"science": text, "calibration": text or ""}.
    HSC: only the CCDs holding the clones (all 112 when the shot's header is not public); Suprime-Cam: the 10 CCDs."""
    smokaid = smokaid or os.environ.get("SMOKA_ID")
    if not smokaid:
        raise ValueError("SMOKA id: pass smokaid= or set $SMOKA_ID")
    head = [f"SMOKAID {smokaid}", f"PURPOSE {purpose}", "COMPRESS GZIP"]
    sci, cal, used = ["# Science frames"], [], {}
    for x in sorted(exps, key=lambda x: x["mjd"]):
        s = slots(x, pos) if x["inst"] == "HSC" else None
        if x["inst"] == "HSC" and s == []:
            continue
        sci += [f"{f} {x['date']}" for f in frames(x, s)]
        if x["inst"] == "HSC":
            used.setdefault((x["date"][:7], x["filt"]), (x["date"], set()))[1].update(s or GEOM)
    if calib:
        for (_, band), (date, sl) in sorted(used.items()):
            c = calibrations(date, band, sl)
            if c:
                cal += [f"# Calibration frames (BIAS + DOMEFLAT {band}, nearest {date})"] + [f"{f} {d}" for f, d in c]
    return dict(science="\n".join(head + sci) + "\n", calibration="\n".join(head + cal) + "\n" if cal else "")


# ---------------------------------------------------------------- reduction of the local frames
def _open(p):
    from astropy.io import fits
    with (gzip.open(p) if str(p).endswith(".gz") else open(p, "rb")) as f:
        with fits.open(f) as F:
            e = next(x for x in F if x.data is not None)
            h = e.header.copy()
            for k in ("CUNIT1", "CUNIT2"):           # raw HSC/Suprime-Cam write 'degree' variants that wcslib rejects
                if str(h.get(k, "")).strip().lower().startswith("deg"): h[k] = "deg"
            return h, e.data.astype(np.float32)


def _amps(h):
    """(data slices, serial overscan columns, gain) per amplifier: HSC T_ keys, Suprime-Cam S_ keys."""
    for p in ("T_", "S_"):
        if f"{p}EFMN11" in h:
            out = []
            for a in range(1, 5):
                if f"{p}EFMN{a}1" not in h:
                    continue
                sl = lambda kind, ax: slice(int(h[f"{p}{kind}MN{a}{ax}"]) - 1, int(h[f"{p}{kind}MX{a}{ax}"]))
                out.append(((sl("EF", 2), sl("EF", 1)), sl("OS", 1), float(h.get(f"{p}GAIN{a}", 1.0))))
            return out
    return None


def raw_ccd(p):
    """Overscan-subtracted, gain-corrected CCD -> (image [e-], header, saturated). The data sections of the amplifiers are
    joined side by side (the raw grid has 16-32 overscan/prescan columns between them: on the sky the CCD is contiguous,
    so a raw-grid cut has 3-5" jumps no WCS can describe); the header CRPIX moves with the first amplifier's origin."""
    from scipy.ndimage import median_filter
    h, raw = _open(p)
    amps = sorted(_amps(h) or [], key=lambda a: a[0][1].start)
    if not amps:
        return np.full(raw.shape, np.nan, np.float32), h, np.zeros(raw.shape, bool)
    parts = []
    for (y, x), ox, gain in amps:
        lev = median_filter(np.median(raw[y, ox.start + 2:ox.stop - 2], axis=1), size=31, mode="nearest")
        parts.append(((raw[y, x] - lev[:, None]) * gain, raw[y, x] >= 65000))
    (y0, x0), _, _ = amps[0]
    if "CRPIX1" in h:
        h["CRPIX1"], h["CRPIX2"] = float(h["CRPIX1"]) - x0.start, float(h["CRPIX2"]) - y0.start
    return np.hstack([a for a, _ in parts]).astype(np.float32), h, np.hstack([s for _, s in parts])


def gaia_refine(img, h, mid, b):
    """Raw HSC headers are a rough focal-plane model ('WCS-ORIG = Rough estimation', no distortion): off axis the true scale
    is up to ~10% smaller and the CCD 1-2' away (measured 7.5% and 66" on a 2015 outer CCD). Scan scale 0.90-1.01 and
    rotation +-3 deg about the centre of the region b (x0, y0, x1, y1: the clones' box with room for the offset; the scale
    changes across a whole CCD), offset histogram +-300" in 4" bins (brightest peaks vs Gaia G < 20.5), then a linear fit
    of the matched stars, and with >= 12 of them a quadratic one written as TAN-SIP (the off-axis distortion leaves ~0.1"
    after an affine fit over a cut). The header unchanged when fewer than 8 stars agree."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from astropy.wcs import WCS
    from .. import extend
    ny, nx = img.shape
    d = np.nan_to_num(img - np.nanmedian(img))
    d = d - ndimage.median_filter(d[::8, ::8], 9).repeat(8, 0).repeat(8, 1)[:ny, :nx]
    sig = 1.4826 * np.median(np.abs(d - np.median(d)))
    sm = ndimage.gaussian_filter(d, 2)
    sm[ndimage.binary_dilation(~np.isfinite(img), iterations=40)] = 0      # saturated stars: halo, spikes and trails
    sm[:30], sm[-30:], sm[:, :30], sm[:, -30:] = 0, 0, 0, 0
    keep = np.zeros(sm.shape, bool)
    keep[b[1]:b[3], b[0]:b[2]] = True
    sm[~keep] = 0
    yy, xx = np.nonzero((sm == ndimage.maximum_filter(sm, 11)) & (sm > 5 * sig))
    if len(yy) < 10:
        return h
    cx, cy, bw, bh = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]
    cell = np.minimum(((yy - b[1]) * 3 // bh) * 3 + (xx - b[0]) * 3 // bw, 8)   # brightest 25 per ninth of the region
    o = np.concatenate([np.flatnonzero(cell == k)[np.argsort(-sm[yy, xx][cell == k])[:25]] for k in range(9)])
    Y, X = np.mgrid[-3:4, -3:4]
    st = [np.clip(d[y - 3:y + 4, x - 3:x + 4], 0, None) for y, x in zip(yy[o], xx[o])]       # first moments: sub-pixel centroids
    px = np.c_[[x + (X * t).sum() / t.sum() for x, t in zip(xx[o], st)], [y + (Y * t).sum() / t.sum() for y, t in zip(yy[o], st)]] - [cx, cy]
    w = WCS(h, naxis=2)
    a0, d0 = (float(v) for v in w.all_pix2world(cx, cy, 0))
    ra, de = w.all_pix2world(px[:, 0] + cx, px[:, 1] + cy, 0)
    std = lambda a, b: _std(a, b, a0, d0) * 3600                        # arcsec (xi, eta) about the CCD centre
    en = std(ra, de).T
    gra, gde, g = extend._gaia(round(a0, 4), round(d0, 4), round(np.hypot(bw, bh) / 2 * PIX / 3600 + 0.1, 2), mid)
    ge = std(gra, gde).T
    best = (0,)
    for s in np.arange(0.90, 1.0101, 0.005):
        for th in np.radians(np.arange(-3, 3.01, 0.25)):
            R = s * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            dd = (ge[None] - (en @ R.T)[:, None]).reshape(-1, 2)
            H, xe, ye = np.histogram2d(dd[:, 0], dd[:, 1], bins=150, range=[[-300, 300], [-300, 300]])
            i, j = np.unravel_index(H.argmax(), H.shape)
            if H[i, j] > best[0]:
                best = (H[i, j], R, np.array([xe[i] + 2, ye[j] + 2]))
    if best[0] < 9:
        return h
    pe, T, A = en @ best[1].T + best[2], cKDTree(ge), np.c_[np.ones(len(px)), px]
    for rad in (6.0, 3.0, 2.0, 1.5):
        dist, idx = T.query(pe, distance_upper_bound=rad)
        m = np.isfinite(dist)
        if m.sum() < 8:
            return h
        c = np.linalg.lstsq(A[m], ge[idx[m]], rcond=None)[0]           # (3, 2): [1, x, y] -> (xi, eta) ["]
        pe = A @ c
    # tangent point at the region centre (constant term ~0, CRPIX ~ the centre), then the quadratic terms
    t = WCS(naxis=2)
    t.wcs.ctype, t.wcs.crval, t.wcs.crpix, t.wcs.cd = ["RA---TAN", "DEC--TAN"], [a0, d0], [1, 1], np.eye(2) / 3600
    a0, d0 = (float(v) for v in t.all_pix2world(c[0, 0], c[0, 1], 0))
    ge = _std(gra, gde, a0, d0).T * 3600
    T, Q = cKDTree(ge), A
    if m.sum() >= 12:
        Q = np.c_[A, px[:, :1] ** 2 / 1e6, px[:, :1] * px[:, 1:] / 1e6, px[:, 1:] ** 2 / 1e6]
    dist, idx = T.query(A @ np.linalg.lstsq(A[m], ge[idx[m]], rcond=None)[0], distance_upper_bound=1.5)
    m = np.isfinite(dist)
    for rad in (1.0, 0.7):
        dist, idx2 = T.query(Q @ np.linalg.lstsq(Q[m], ge[idx[m]], rcond=None)[0], distance_upper_bound=rad)
        if np.isfinite(dist).sum() < 8:
            break
        m, idx = np.isfinite(dist), idx2
    c = np.linalg.lstsq(Q[m], ge[idx[m]], rcond=None)[0]
    C = c[1:3].T                                                        # ["/px], rows (xi, eta)
    h = h.copy()
    for k in [k for k in h if k.startswith(("PC", "CDELT", "PV", "A_", "B_", "AP_", "BP_"))]:
        del h[k]
    crpix = np.linalg.solve(C, -c[0]) + [cx, cy]
    sip = "-SIP" if len(c) > 3 else ""
    h["CTYPE1"], h["CTYPE2"], h["CRVAL1"], h["CRVAL2"] = "RA---TAN" + sip, "DEC--TAN" + sip, a0, d0
    h["CRPIX1"], h["CRPIX2"] = float(crpix[0] + 1), float(crpix[1] + 1)
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = (float(v) / 3600 for v in C.ravel())
    if sip:                                                             # pixel-space quadratic terms about CRPIX (~ the centre)
        h["A_ORDER"] = h["B_ORDER"] = 2
        for (i, j), (qa, qb) in zip(((2, 0), (1, 1), (0, 2)), np.linalg.solve(C, c[3:].T).T / 1e6):
            h[f"A_{i}_{j}"], h[f"B_{i}_{j}"] = float(qa), float(qb)
    h["WCS-ORIG"], h["WCSNMAT"] = "Gaia DR3 (orbitsift smoka.gaia_refine)", int(m.sum())
    return h


def _std(a, d, a0, d0):
    """Gnomonic standard coordinates [deg] of (a, d) about (a0, d0)."""
    a, d, a0, d0 = (np.radians(np.asarray(v, float)) for v in (a, d, a0, d0))
    c = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(a - a0)
    return np.degrees(np.vstack([np.cos(d) * np.sin(a - a0) / c, (np.sin(d) * np.cos(d0) - np.cos(d) * np.sin(d0) * np.cos(a - a0)) / c]))


def masters(h):
    """Median BIAS and normalised median flat of the local calibration frames with this DET-ID (flats: same filter), nearest
    in time, 3 each; cached per (DET-ID, the frames used). -> (bias, flat), None when missing."""
    det, filt, mjd = int(h.get("DET-ID", -1)), h.get("FILTER01"), float(h.get("MJD", 0))
    idx = cached_json(cache("smoka", "calib_index.json"), lambda: {})
    for p in folder().glob("*.fits*"):                                  # headers of the calibration frames, read once
        if p.name not in idx:
            try:
                hh = _open(p)[0]
                idx[p.name] = dict(typ=hh.get("DATA-TYP"), det=int(hh.get("DET-ID", -1)), filt=hh.get("FILTER01"), mjd=float(hh.get("MJD", 0)))
            except Exception:                                           # noqa: BLE001  unreadable file: skipped
                idx[p.name] = dict(typ=None)
            cache("smoka", "calib_index.json").write_text(json.dumps(idx))
    near = lambda c: sorted(c, key=lambda n: abs(idx[n]["mjd"] - mjd))[:3]
    bias = near([n for n, x in idx.items() if x.get("typ") == "BIAS" and x["det"] == det])
    flat = near([n for n, x in idx.items() if x.get("typ") in ("DOMEFLAT", "SKYFLAT") and x["det"] == det and x["filt"] == filt])
    B = np.median([raw_ccd(folder() / n)[0] for n in bias], axis=0) if bias else None
    F = None
    if flat:
        fl = []
        for n in flat:
            a = raw_ccd(folder() / n)[0] - (B if B is not None else 0)
            fl.append(a / np.nanmedian(a))
        F = np.nanmedian(fl, axis=0)
        F[(F < 0.5) | (F > 1.5)] = np.nan
    return B, F


def fetch(exp, pos, outdir):
    from astropy.wcs import WCS
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    paths = []
    for fid in frames(exp):
        p = local(fid)
        if p is None:
            continue
        path = outdir / f"smoka_{fid}.fits.fz"
        if stale(path, ra, dec, PAD / PIX):
            img, h, sat = raw_ccd(p)
            w = WCS(h, naxis=2)
            if not w.has_celestial:
                continue
            mid = (float(h["MJD-STR"]) + float(h["MJD-END"])) / 2 if "MJD-END" in h else float(h.get("MJD", exp["mjd"])) + exp["exptime"] / 2 / 86400
            b = box(w, img.shape[1], img.shape[0], *pos(mid, SITE), (PAD + 300) / PIX)     # rough header: 1-2' off
            if b is None:
                continue
            if exp["inst"] == "HSC":
                B, F = masters(h)
                img = (img - (B if B is not None else 0)) / (F if F is not None else 1)
            img[sat] = np.nan
            h = gaia_refine(img, h, mid, b)
            b = box(WCS(h, naxis=2), img.shape[1], img.shape[0], *pos(mid, SITE), PAD / PIX)
            if b is None:
                continue
            write_cut(path, img[b[1]:b[3], b[0]:b[2]], h, mid, float(h.get("EXPTIME", exp["exptime"])), str(h.get("FILTER01", exp["filt"])),
                      SITE, exp["inst"], fid, b[0], b[1], saturate=1e30)
        paths.append(path)
    return paths
