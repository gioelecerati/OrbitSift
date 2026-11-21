"""Local exposure tables (DECam from NOIRLab, CFHT MegaCam from CADC, Subaru HSC from SMOKA): one format, the
footprints of the three cameras, mid-exposure times from the headers, and which exposures hold a clone cloud.
Everything here runs on this machine: coverage is decided from the tables, nothing about a target is sent.

Table format (CSV or CSV.gz, one row per exposure): ``COLUMNS``. ``read`` also takes, by their header line, the tables
the survey already has: the ``extend --exposures`` CSV, the CFHT catalogue (``productID``), the SMOKA shot list
(``expid``), the NSC DR2 exposure table (``depth95``) and the survey's ``expo.npz``.
"""
import csv
import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import orbit

COLUMNS = ("exposure", "inst", "site", "mjd_mid", "exptime", "band", "ra", "dec", "depth", "depth_src", "public", "date", "pa")
FLOATS = ("mjd_mid", "exptime", "ra", "dec", "depth", "pa")
SITE = {"DECam": "W84", "MegaCam": "568", "HSC": "T09"}
INST = {"CTIO-4m/DECam": "DECam", "CFHT/MegaCam": "MegaCam", "Subaru/HSC": "HSC"}
PREFIX = {"c4d": "DECam", "k4m": "Mosaic3", "ksb": "90prime"}            # NSC DR2 exposure names
# 5-sigma point-source depth when the archive gives none [E]: MegaCam 24.1 + 1.25 log10(t / 120) + band term
# (Elixir typical, seeing 0.7"); HSC M5(band) + 1.25 log10(t / 150) (the survey's SMOKA model)
# ponytail: depth from exposure time only where the archive gives none; a measured depth column replaces it.
MODEL = {"MegaCam": (24.1, 120.0, dict(g=0.2, r=0.0, i=-0.3, z=-1.0, VR=0.3)),
         "HSC": (0.0, 150.0, dict(g=25.6, r=25.2, i=24.9, z=24.0, Y=23.2, VR=25.6))}
GEOM = {int(k): v for k, v in json.loads((Path(__file__).parent / "archives" / "decam_geom.json").read_text()).items()}
DECAM_HALF = (0.1496, 0.0748)       # CCD half size [deg] (xi, eta)
S30_DEAD = (56626.0, 57720.0)       # S30 (HDU 1) dead between these MJDs
MEGACAM_HALF = (0.48, 0.47)         # whole mosaic, north up, gaps ignored (~8 % of the area)
HSC_RADIUS = 0.75


def band(b):
    """Archive filter name -> g r i z Y VR u (HSC-r2 -> r, EB-gri / gri -> VR)."""
    b = (str(b).replace("HSC-", "").replace("EB-", "").split() or [""])[0].split(".")[0]
    if b.lower() == "gri":
        return "VR"
    if b in ("Y", "VR"):
        return b
    return b[:1].lower() if b[:1].lower() in "ugriz" and len(b) <= 2 else b


def model_depth(inst, b, t):
    m = MODEL.get(inst)
    if m is None or b not in m[2] or not t > 0:
        return np.nan
    return m[0] + m[2][b] + 1.25 * math.log10(t / m[1])


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def _rows(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def _row(exposure, inst, mid, exptime, b, ra, dec, depth=np.nan, public="1", date="", pa=np.nan):
    b = band(b)
    src = "table"
    if not np.isfinite(depth):
        depth, src = model_depth(inst, b, exptime), "model"
    return dict(exposure=str(exposure), inst=inst, site=SITE.get(inst, ""), mjd_mid=mid, exptime=exptime, band=b, ra=ra,
                dec=dec, depth=depth, depth_src=src if np.isfinite(depth) else "", public=str(public), date=date, pa=pa)


def _parse(path):
    """One table in any of the known formats -> list of row dicts in the format above."""
    if str(path).endswith(".npz"):                         # the survey's expo.npz (DECam, mid times, measured depths)
        x = np.load(path)
        return [_row(n, "DECam", float(m), float(t), b, float(a), float(d), float(dp)) for n, m, t, b, a, d, dp in
                zip(x["name"], x["mid"], x["exptime"], x["band"], x["ra"], x["dec"], x["depth"])]
    R = _rows(path)
    if not R:
        return []
    k = R[0].keys()
    if "exposure" in k and "inst" in k:                    # this module's own format
        return [dict(r, **{c: _f(r.get(c)) for c in FLOATS}, band=band(r["band"])) for r in R]
    if "productID" in k:                                   # CFHT catalogue: mjd = start of the observation
        return [_row(r["productID"], "MegaCam", _f(r["mjd"]) + _f(r["exptime"]) / 172800, _f(r["exptime"]), r["band"],
                     _f(r["ra"]), _f(r["dec"]), public=r.get("public", "1")) for r in R]
    if "expid" in k and "mjd_mid" in k:                    # SMOKA shot list
        return [_row(r["expid"], "HSC", _f(r["mjd_mid"]), _f(r["exptime"]), r["band"], _f(r["ra"]), _f(r["dec"]),
                     _f(r.get("lim_mag")), date=r.get("date", "")) for r in R]
    if "exposure" in k and "depth95" in k:                 # NSC DR2 exposure table: mjd = start
        return [_row(r["exposure"], PREFIX.get(r["exposure"][:3], "DECam"), _f(r["mjd"]) + _f(r["exptime"]) / 172800,
                     _f(r["exptime"]), r["filter"], _f(r["ra"]), _f(r["dec"]), _f(r["depth95"])) for r in R]
    if "Image" in k and "Telescope/Instrument" in k:       # extend --exposures table: MJD = start (as SSOIS)
        return [_row(r["Image"], INST.get(r["Telescope/Instrument"], r["Telescope/Instrument"]),
                     _f(r["MJD"]) + _f(r["Exptime"]) / 172800, _f(r["Exptime"]), r["Filter"], _f(r["ra"]), _f(r["dec"]))
                for r in R]
    raise ValueError(f"{path}: unknown exposure table format (columns {', '.join(list(k)[:8])})")


def _arrays(rows):
    return {c: np.array([r.get(c, np.nan if c in FLOATS else "") for r in rows], float if c in FLOATS else str)
            for c in COLUMNS}


def read(path):
    """One table -> dict of arrays (``COLUMNS``). An .npz copy is kept in <cache>/exposures/sidecar (the DECam table
    has 523,107 rows) and used while it is newer than the table."""
    from .config import cache_dir
    p = Path(path)
    key = hashlib.sha1(str(p.resolve()).encode()).hexdigest()[:16]
    side = cache_dir() / "exposures" / "sidecar" / f"{p.name}.{key}.npz"
    if side.exists() and side.stat().st_mtime >= p.stat().st_mtime:
        with np.load(side) as z:
            return {c: z[c] for c in COLUMNS}
    T = _arrays(_parse(p))
    side.parent.mkdir(parents=True, exist_ok=True)
    tmp = side.with_name(side.name + ".tmp.npz")
    np.savez(tmp, **T)
    tmp.replace(side)
    return T


def load(paths):
    """Several tables -> one, de-duplicated by (inst, exposure) (the first table wins)."""
    Ts = [read(p) for p in paths]
    if not Ts:
        return _arrays([])
    T = {c: np.concatenate([t[c] for t in Ts]) for c in COLUMNS}
    _, u = np.unique(np.char.add(np.char.add(T["inst"], "|"), T["exposure"]), return_index=True)
    u = np.sort(u)
    return {c: v[u] for c, v in T.items()}


def write(path, T):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i in range(len(T["exposure"])):
            w.writerow(["" if c in FLOATS and not np.isfinite(T[c][i]) else
                        f"{T[c][i]:.8f}" if c == "mjd_mid" else T[c][i] for c in COLUMNS])


# ---------------------------------------------------------------- footprints
def _tan(ra, dec, ra0, dec0):
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.degrees(np.cos(d) * np.sin(a - a0) / c)
    eta = np.degrees((np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / c)
    return np.where(c > 0, xi, np.inf), np.where(c > 0, eta, np.inf)


def on_chip(inst, ra, dec, ra0, dec0, mjd, margin=15.0):
    """Chip index of each position on its exposure (pointing ra0, dec0 at mjd), -1 in a gap, on a dead chip or off.
    DECam: the 61 CCDs of decam_geom.json; MegaCam and HSC: 0 inside the field (the CCD is then chosen from the
    file's header WCS). ``inst`` is a name or an array of names."""
    ra, dec, ra0, dec0, mjd = (np.atleast_1d(np.asarray(v, float)) for v in (ra, dec, ra0, dec0, mjd))
    inst = np.broadcast_to(np.asarray(inst, str), ra.shape)
    xi, eta = _tan(ra, dec, ra0, dec0)
    m = margin / 3600
    out = np.full(ra.shape, -1)
    dc = inst == "DECam"
    if dc.any():
        hx, hy = DECAM_HALF[0] - m, DECAM_HALF[1] - m
        for k, (cx, cy) in GEOM.items():
            on = dc & (np.abs(xi - cx) < hx) & (np.abs(eta - cy) < hy)
            if k == 1:
                on &= ~((mjd > S30_DEAD[0]) & (mjd < S30_DEAD[1]))
            out[on] = k
    out[(inst == "MegaCam") & (np.abs(xi) < MEGACAM_HALF[0] - m) & (np.abs(eta) < MEGACAM_HALF[1] - m)] = 0
    out[(inst == "HSC") & (np.hypot(xi, eta) < HSC_RADIUS - m)] = 0
    return out


# ---------------------------------------------------------------- times
def _iso_mjd(s):
    t = datetime.datetime.fromisoformat(str(s).strip())
    return (t - datetime.datetime(1858, 11, 17)).total_seconds() / 86400


def mid_time(h0, inst):
    """UTC MJD at mid-exposure of a frame from its primary header -> (mid, exptime, keywords used).
    DECam: MJD-OBS + EXPTIME / 2. MegaCam: middle of SHUTOPEN and SHUTCLOS (MJD-OBS is the start of the observation, the
    shutter opens 2-3 s later); without them MJD-OBS + EXPTIME / 2, flagged. HSC: (MJD-STR + MJD-END) / 2."""
    t = float(h0.get("EXPTIME", 0.0))
    if inst == "MegaCam":
        try:
            return (_iso_mjd(h0["SHUTOPEN"]) + _iso_mjd(h0["SHUTCLOS"])) / 2, t, "SHUTOPEN/SHUTCLOS"
        except (KeyError, ValueError, TypeError):
            return float(h0["MJD-OBS"]) + t / 172800, t, "MJD-OBS+EXPTIME/2 (fallback: no shutter keywords)"
    if inst == "HSC" and "MJD-STR" in h0 and "MJD-END" in h0:
        return (float(h0["MJD-STR"]) + float(h0["MJD-END"])) / 2, t, "MJD-STR/MJD-END"
    return float(h0["MJD-OBS"]) + t / 172800, t, "MJD-OBS+EXPTIME/2"


def night(mjd, site):
    """Night label at a site (changes at local noon), as extend.night."""
    return int(math.floor(mjd + orbit.site_constants(site)[0] / 360 - 0.5))


# ---------------------------------------------------------------- coverage
def vmag(H, state, t0, mjd, site):
    """V of a clone at mjd from H (no phase term), seen from site."""
    jd, obs = orbit.observer(np.atleast_1d(mjd), site)
    p = orbit.kepler(state[None, :3], state[None, 3:], jd - t0)[0]
    return H + 5 * np.log10(np.linalg.norm(p, axis=1) * np.linalg.norm(p - obs, axis=1))


def covered(T, S, t0, H, used_mjd, rule, sites=None):
    """Every exposure of table T where the nominal prediction (clone 0 of S) falls on a live chip with the rule's
    margin, in a rule band, exptime >= min_exptime, finite depth -> list of dict with the predicted magnitude and S/N,
    the clone extent (rounded as the survey's plans; snr_raw, ext_raw unrounded for the cuts), the time to
    the nearest input row and the arm: 'own' (within row_time_match of a row),
    'unused' (more than unused_dt from every row) or 'near' (neither). Pointings farther than 1.3 deg are skipped."""
    m = np.isin(T["band"], list(rule["colour"])) & (T["exptime"] >= rule["min_exptime"]) & np.isfinite(T["depth"])
    m &= np.isin(T["inst"], list(SITE))
    if sites:
        m &= np.isin(T["site"], list(sites))
    used = np.sort(np.asarray(used_mjd, float))
    out = []
    for site in np.unique(T["site"][m]):
        ix = np.nonzero(m & (T["site"] == site))[0]
        if not len(ix):
            continue
        R, D = orbit.predict(S[:1], t0, T["mjd_mid"][ix], str(site))
        R, D = R[0], D[0]
        cs = np.sin(np.radians(D)) * np.sin(np.radians(T["dec"][ix])) + \
            np.cos(np.radians(D)) * np.cos(np.radians(T["dec"][ix])) * np.cos(np.radians(R - T["ra"][ix]))
        k = cs > math.cos(math.radians(1.3))
        ix, R, D = ix[k], R[k], D[k]
        k = on_chip(T["inst"][ix], R, D, T["ra"][ix], T["dec"][ix], T["mjd_mid"][ix], rule["ccd_margin"]) >= 0
        ix, R, D = ix[k], R[k], D[k]
        if not len(ix):
            continue
        mid = T["mjd_mid"][ix]
        mb = vmag(H, S[0], t0, mid, str(site)) + np.array([rule["colour"][b] for b in T["band"][ix]])
        snr = 5 * 10 ** (-0.4 * (mb - T["depth"][ix]))
        Rc, Dc = orbit.predict(S, t0, mid, str(site))
        R2, D2 = orbit.predict(S[:1], t0, mid + 0.05, str(site))
        if len(used):
            j = np.clip(np.searchsorted(used, mid), 1, len(used)) - 1
            dt = np.minimum(np.abs(mid - used[j]), np.abs(mid - used[np.minimum(j + 1, len(used) - 1)]))
        else:
            dt = np.full(len(mid), np.inf)
        for j, e in enumerate(ix):
            ext95, q99 = _extent(Rc[:, j], Dc[:, j], R[j], D[j])
            dx = ((R2[0, j] - R[j] + 180) % 360 - 180) * math.cos(math.radians(D[j]))
            arm = "own" if dt[j] * 86400 <= rule["row_time_match"] else "unused" if dt[j] > rule["unused_dt"] else "near"
            out.append(dict(exposure=str(T["exposure"][e]), inst=str(T["inst"][e]), site=str(site), mid=float(mid[j]),
                            night=night(float(mid[j]), str(site)), band=str(T["band"][e]), exptime=float(T["exptime"][e]),
                            depth=round(float(T["depth"][e]), 2), depth_src=str(T["depth_src"][e]), public=str(T["public"][e]),
                            date=str(T["date"][e]), ra=float(R[j]), dec=float(D[j]),
                            pa=round(math.degrees(math.atan2(dx, D2[0, j] - D[j])), 2), ext95=round(ext95, 3),
                            q99=round(q99, 3), m_pred=round(float(mb[j]), 2), snr_pred=round(float(snr[j]), 1),
                            snr_raw=float(snr[j]), ext_raw=ext95,
                            dt_row=float(dt[j]), arm=arm))
    return sorted(out, key=lambda x: x["mid"])


def _extent(R, D, r0, d0):
    """95 % extent (major axis, orbit.extent) and the 99th percentile of the clone offsets from the nominal point ["]."""
    e = max(orbit.extent(R, D))
    off = np.hypot(((R - r0 + 180) % 360 - 180) * math.cos(math.radians(d0)), D - d0) * 3600
    return float(e), float(np.percentile(off, 99))
