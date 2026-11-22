"""NOIRLab Astro Data Archive: DECam Community Pipeline CCDs (instcal), public ones only; the CCD is downloaded,
cut and deleted (the archive has no cutout service). Also the older NOIRLab imagers (KPNO 90prime, Mosaic-1.1/3, CTIO
Mosaic-2): their SSOIS rows carry the md5 of a raw or processed file; the instcal file of the same exposure (same
DATE-OBS) is used when public, otherwise the raw one, overscan-subtracted and trimmed (no flat)."""
import hashlib
import json
import math
import tempfile

import numpy as np

from .. import config, images, net, orbit
from . import PAD, box, cache, cached_json, section, stale, write_cut

# SSOIS name -> (NOIRLab instrument, MPC site, short name)
OTHER = {"KPNO-2.3m/90prime": ("90prime", "695", "90prime"), "KPNO-4m/Mosaic1.1": ("mosaic_1_1", "695", "Mosaic1.1"),
         "KPNO-4m/Mosaic3": ("mosaic3", "695", "Mosaic3"), "CTIO-4m/Mosaic2": ("mosaic_2", "807", "Mosaic2")}
INSTRUMENTS = ("CTIO-4m/DECam",) + tuple(OTHER)
SITE = "W84"
# Read caches made before 15 Nov 2026 too (CCD lists per exposure, cuts named by exposure), with their defect: only to
# replay a fixture recorded that way (benchmarks/validate.py with an old extend bundle). Never for new measurements.
LEGACY = False


def exposures(rows, V=None):
    out = {}
    for r in rows:
        img = r["Image"].split()[0]
        if r["Telescope/Instrument"] in INSTRUMENTS and img.startswith("c4d_") and float(r["Exptime"]) >= 30:
            out.setdefault(img[:17], dict(archive="noirlab", id=img[:17], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                          filt=r["Filter"], inst="DECam", site=SITE))
        elif r["Telescope/Instrument"] in OTHER and float(r["Exptime"]) >= 30 and len(r["Image"].split()) == 2:
            noao, site, short = OTHER[r["Telescope/Instrument"]]
            x = out.setdefault((short, round(float(r["MJD"]), 5)), dict(archive="noirlab", id=img.split(".")[0], mjd=float(r["MJD"]),
                                                                         exptime=float(r["Exptime"]), filt=r["Filter"], inst=short,
                                                                         noao=noao, site=site, md5=[]))
            if r["Image"].split()[1] not in x["md5"]:                  # raw, instcal and resampled rows of one exposure
                x["md5"].append(r["Image"].split()[1])
    return list(out.values())


def _find(search):
    body = dict(outfields=["md5sum", "archive_filename", "release_date", "proc_type", "prod_type", "dateobs_min", "caldat", "instrument"],
                search=search)
    return json.loads(net.fetch(f"{images.ARCHIVE}/api/adv_search/find/?limit=5000&format=json", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, timeout=900))[1:]


def product(exp):
    """The file to cut for a non-DECam exposure (cached): the public instcal image with the DATE-OBS of the SSOIS file
    (Legacy Surveys 'ls9' reprocessing first, then the newest name), else the public raw image -> dict or None."""
    def find():
        recs = [x for m in exp["md5"] for x in _find([["md5sum", m]])]
        today = str(np.datetime64("today"))
        if not recs:
            return None
        t, night = recs[0]["dateobs_min"][:19], recs[0]["caldat"]
        same = [x for x in _find([["instrument", exp["noao"]], ["caldat", night, night], ["prod_type", "image"]])
                if (x["dateobs_min"] or "")[:19] == t and str(x.get("release_date") or "9999")[:10] <= today]
        for proc in ("instcal", "raw"):
            c = [x for x in same if x["proc_type"] == proc]
            if c:
                x = max(c, key=lambda x: ("ls9" in x["archive_filename"], x["archive_filename"]))
                return dict(md5sum=x["md5sum"], archive_filename=x["archive_filename"], raw=proc == "raw")
        return None
    return cached_json(cache("noirlab", f"{exp['inst']}_{exp['id']}.json"), find)


def _headers(md5):
    return cached_json(cache("noirlab", "hdr", md5 + ".json.gz"),
                       lambda: json.loads(net.fetch(f"{images.ARCHIVE}/api/header/{md5}/?format=json", timeout=300)))


def _fetch_other(exp, pos, outdir):
    import warnings
    from astropy.io import fits
    from astropy.time import Time
    from astropy.wcs import WCS, FITSFixedWarning
    from . import raw_amp, tan_header
    p = product(exp)
    if p is None:
        return []
    H = _headers(p["md5sum"])
    h0 = H[0]
    mid = (float(h0["MJD-OBS"]) if h0.get("MJD-OBS") else Time(h0["DATE-OBS"], scale="utc").mjd) + float(h0["EXPTIME"]) / 2 / 86400
    ra, dec = pos(mid, exp["site"])
    paths = []
    for k, e in enumerate(H[1:], 1):
        if "CRVAL1" not in e or "NAXIS1" not in e:
            continue
        h = tan_header(fits.Header({q: v for q, v in e.items() if isinstance(v, (int, float, str)) and len(q) <= 8
                                    and q not in ("COMMENT", "HISTORY", "")}))
        nx, ny = int(e.get("ZNAXIS1", e["NAXIS1"])), int(e.get("ZNAXIS2", e["NAXIS2"]))
        x0 = y0 = 0
        if p["raw"]:
            ds = section(h["DATASEC"])
            x0, y0, nx, ny = ds[1].start, ds[0].start, ds[1].stop - ds[1].start, ds[0].stop - ds[0].start
        hw = h.copy()
        hw["CRPIX1"], hw["CRPIX2"] = float(h["CRPIX1"]) - x0, float(h["CRPIX2"]) - y0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FITSFixedWarning)
            w = WCS(hw, naxis=2)
        pix = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600)
        b = box(w, nx, ny, ra, dec, PAD / pix)
        if b is None:
            continue
        path = outdir / poskey(ra, dec) / f"{exp['inst']}_{exp['id']}_{k}.fits.fz"
        if stale(path, ra, dec, PAD / pix):
            with tempfile.TemporaryDirectory(dir=config.cache_dir()) as tmp:
                with fits.open(images.retrieve(dict(p, hdu_idx=k - 1), tmp)) as f:
                    d = f[-1].data
                    sat = float(e.get("SATURATE") or h0.get("SATURATE") or 60000)
                    if p["raw"]:
                        d, _, lev = raw_amp(d, h)
                        sat = min(sat, 65535) - lev
                    write_cut(path, d[b[1]:b[3], b[0]:b[2]], hw, mid, h0["EXPTIME"], str(h0.get("FILTER", "")).split()[0], exp["site"],
                              exp["inst"], p["archive_filename"].split("/")[-1] + f"[{k}]", b[0], b[1], saturate=sat)
        paths.append(path)
    return paths


def poskey(ra, dec):
    """Cache key of a set of positions (rounded to 1e-5 deg): CCD lists and cuts are made for these positions only."""
    a = np.round(np.c_[np.atleast_1d(ra) % 360, np.atleast_1d(dec)].astype(float), 5) + 0.0      # (+ 0.0: no -0.0)
    return hashlib.sha1(a.tobytes()).hexdigest()[:16]


def ccds(exp, ra, dec):
    """Public instcal HDUs of the exposure that hold any of the positions (one per CCD, reprocessed ls9 version first).
    Cached under the exposure AND the positions: the list holds only the CCDs that hold these positions, so another
    object on the same exposure (or a moved cloud) never reuses it. Keyed by exposure alone, the first object measured
    on an exposure fixed the CCDs of every later one: those then measured nothing ('no CCD' or off the cut) although a
    CCD held them (found in the survey on 15 Nov 2026: ~1,900 frames). Empty lists are not cached."""
    def hold(x):
        dx = ((ra - x["ra_center"] + 180) % 360 - 180) * np.cos(np.radians(dec))
        return bool(((np.abs(dx) < images.CCD_HALF[0]) & (np.abs(dec - x["dec_center"]) < images.CCD_HALF[1])).any())

    def find():
        a0, d0 = orbit.centre_ra(ra, np.median), float(np.median(dec))
        r = float(np.max(images._sep(ra, dec, a0, d0)))
        recs = images.archive_hdus(round(a0, 1), round(d0, 1), math.ceil((r + 0.25) * 10) / 10)   # rounded: one search per field
        today = str(np.datetime64("today"))
        best = {}
        for x in recs:
            name = x["archive_filename"].split("/")[-1]
            if not name.startswith(exp["id"]) or x.get("ra_center") is None or x.get("file_release_date", "9999")[:10] > today:
                continue
            if not hold(x):
                continue
            k, rank = x["hdu_idx"], ("ls9" in name, name)
            if k not in best or rank > best[k][0]:
                best[k] = rank, {c: x[c] for c in ("archive_filename", "hdu_idx", "md5sum", "file_dateobs", "filter", "exposure", "proposal",
                                                   "ra_center", "dec_center")}
        best = {k: v for k, (_, v) in best.items()}
        return sorted(best.values(), key=lambda x: x["hdu_idx"])
    path = cache("noirlab", "pos", f"{exp['id']}_{poskey(ra, dec)}.json")      # (the old per-exposure files are not read)
    if path.exists():
        return json.loads(path.read_bytes())
    old = cache("noirlab", exp["id"] + ".json")
    if LEGACY and old.exists():
        return json.loads(old.read_bytes())
    got = by_name(exp, ra, dec) if exp.get("by_id") else find() or by_header(exp, ra, dec)
    if got:
        net.save(path, json.dumps(got))
    return got


def by_header(exp, ra, dec):
    """Fallback when the SIA HDU index has no record of the exposure (audit 7 Nov 2026: 431 of 922 DECam exposures of the
    Nov 3-5 extension runs had an empty index list; for 164 of them the per-HDU headers put the object on a CCD): find the
    public instcal files of the exposure with adv_search (date + box), read their HDU headers (JSON, no pixels) and keep the
    HDUs whose footprint holds a position. Newest file version first. UNTESTED here (written offline from dmeas._hdr_ccds)."""
    import datetime
    import warnings
    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning
    a0, d0 = orbit.centre_ra(ra, np.median), float(np.median(dec))
    day = datetime.date(2000 + int(exp["id"][4:6]), int(exp["id"][6:8]), int(exp["id"][8:10]))
    h = 1.2
    if not net.exact():                               # the box around the tile cell, not around the positions
        a0, d0, grow = net.snap(a0, d0)
        h = round(h + grow, 2)
    c = 1 / max(np.cos(np.radians(min(89.0, abs(d0) + h - 1.2))), 0.05)
    body = dict(outfields=["md5sum", "archive_filename", "release_date", "proc_type", "prod_type"],
                search=[["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"],
                        ["caldat", str(day - datetime.timedelta(1)), str(day)],
                        ["ra_center", round((a0 - h * c) % 360, 4), round((a0 + h * c) % 360, 4)], ["dec_center", d0 - h, d0 + h]])
    q = json.dumps(body).encode()                    # cached like the SIA searches (the answer to a past date does not change)
    res = cached_json(cache("noirlab", "find", hashlib.sha1(q).hexdigest()[:16] + ".json"), lambda: json.loads(net.fetch(
        f"{images.ARCHIVE}/api/adv_search/find/?limit=2000&format=json", data=q, headers={"Content-Type": "application/json"}, timeout=900)))[1:]
    today = str(np.datetime64("today"))
    vs = sorted((x for x in res if x["archive_filename"].split("/")[-1].startswith(exp["id"]) and str(x.get("release_date", "9999"))[:10] <= today),
                key=lambda x: x["archive_filename"], reverse=True)
    for x in vs:
        H = _headers(x["md5sum"])                     # cached: the lists are per position, the headers are not
        out = []
        for k, e in enumerate(H[1:]):
            if "CRVAL1" not in e or "NAXIS1" not in e:
                continue
            h = fits.Header({q: v for q, v in e.items() if isinstance(v, (int, float, str)) and len(q) <= 8 and q not in ("COMMENT", "HISTORY", "")})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                px, py = WCS(h).all_world2pix(np.asarray(ra), np.asarray(dec), 0)
            if ((px > -20) & (px < e["NAXIS1"] + 20) & (py > -20) & (py < e["NAXIS2"] + 20)).any():
                out.append(dict(archive_filename=x["archive_filename"], hdu_idx=k, md5sum=x["md5sum"], file_dateobs=None, filter=None,
                                exposure=None, proposal=None))   # no CCD centre: not re-validated by hold()
        if out:
            return out
    return []


def _search(search, limit):
    q = json.dumps(dict(outfields=["md5sum", "archive_filename", "release_date", "dateobs_min"], search=[
        ["instrument", "decam"], ["proc_type", "instcal"], ["prod_type", "image"]] + search)).encode()
    return json.loads(net.fetch(f"{images.ARCHIVE}/api/adv_search/find/?limit={limit}&format=json", data=q,
                                headers={"Content-Type": "application/json"}, timeout=300))[1:]


def files_by_name(eid, mjd=None):
    """Public-or-not instcal files of a DECam exposure, found by its NAME only (no position is sent): the archive names
    that contain ``<eid>_ooi``. 2013-14 NSC names that are not archive names (old Community Pipeline 'tu2199234', or a
    c4d name the archive lacks) fall back to the exposure START (UTC MJD ``mjd``): the instcal files of that hour and the
    next whose dateobs_min is within 3 s of it (archive names stamp a later time: tu2199234 = c4d_140301_030651).
    Cached when found. = the survey's exposure-ID guard (decamrec img.py _files, 17 Nov 2026)."""
    import datetime
    path = cache("noirlab", "name", eid + ".json")
    if path.exists():
        return json.loads(path.read_bytes())
    out = [x for x in _search([["archive_filename", eid + "_ooi", "icontains"]], 20)]
    if not out and mjd is not None:
        t = datetime.datetime(1858, 11, 17, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=float(mjd))
        for h in sorted({(t + datetime.timedelta(minutes=m)).strftime("c4d_%y%m%d_%H") for m in (0, 20)}):
            for x in _search([["archive_filename", h, "icontains"]], 2000):
                try:
                    d = abs(images.mjd_of(str(x["dateobs_min"]).rstrip("Z")) - float(mjd)) * 86400    # any fraction length (3.10's fromisoformat takes 3 or 6 digits only)
                except ValueError:
                    continue
                if d < 3 and "_ooi_" in x["archive_filename"]:
                    out.append(x)
    out = [{k: x.get(k) for k in ("md5sum", "archive_filename", "release_date")} for x in out]
    if out:
        net.save(path, json.dumps(out).encode())
    return out


def by_name(exp, ra, dec):
    """ID-only CCD list (``exp['by_id']``: extend with local exposure tables, unused): the exposure's files by name
    (``files_by_name``), their HDU headers by md5, and the HDUs whose footprint holds a position, chosen here. Per HDU the
    Legacy Surveys 'ls9' reprocessing first, then the highest name. Nothing in the requests depends on the positions."""
    import warnings
    from astropy.io import fits
    from astropy.wcs import WCS, FITSFixedWarning
    today = str(np.datetime64("today"))
    best = {}
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    held = np.zeros(len(ra), bool)
    files = [f for f in files_by_name(exp["id"], exp.get("mjd")) if str(f.get("release_date") or "9999")[:10] <= today]
    pref = lambda f: ("ls9" in f["archive_filename"].split("/")[-1], f["archive_filename"].split("/")[-1])
    for f in sorted(files, key=pref, reverse=True):      # preferred file first: one CCD per position, from the preferred file
        if held.all():
            break                                          # a lower file can only add an HDU no position needs
        name = f["archive_filename"].split("/")[-1]
        for k, e in enumerate(_headers(f["md5sum"])[1:]):
            if "CRVAL1" not in e or "NAXIS1" not in e:
                continue
            h = fits.Header({q: v for q, v in e.items() if v is not None and isinstance(v, (int, float, str)) and len(q) <= 8
                             and q not in ("COMMENT", "HISTORY", "")})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FITSFixedWarning)
                x, y = WCS(h).all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0, quiet=True)
            inside = (x >= 0) & (x < e["NAXIS1"]) & (y >= 0) & (y < e["NAXIS2"])
            held |= inside
            if inside.any() and (k not in best or ("ls9" in name, name) > best[k][0]):
                best[k] = ("ls9" in name, name), dict(archive_filename=f["archive_filename"], hdu_idx=k, md5sum=f["md5sum"], file_dateobs=None,
                                                     filter=None, exposure=None, proposal=None)
    return [v for _, (_, v) in sorted(best.items())]


def fetch(exp, pos, outdir):
    if exp["inst"] != "DECam":
        return _fetch_other(exp, pos, outdir)
    from astropy.io import fits
    from astropy.wcs import WCS
    ra, dec = pos(exp["mjd"] + exp["exptime"] / 2 / 86400, SITE)
    paths = []
    for rec in ccds(exp, ra, dec):
        path = outdir / poskey(ra, dec) / f"{exp['id']}_{rec['hdu_idx']}.fits.fz"     # one cut folder per position set
        if LEGACY and not path.exists() and (outdir / path.name).exists():
            path = outdir / path.name
        if stale(path, ra, dec, PAD / images.PIX):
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
