"""The MPC Isolated Tracklet File as one more archive (``orbitsift itf``).

The ITF holds millions of observations that the MPC could not link to any object: one-night tracklets of every
station. A candidate's orbit can find its own unlinked tracklets there. Download the file yourself
(https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz, about 1 GB); ``load`` parses it once (80-column MPC format)
into one-night tracklets of a station (>= 2 observations over >= 0.15 h, slower than 25"/h) and keeps them as an .npz
next to it.

``search``: tracklets inside the orbit-clone cloud at their time (95% extent + 120", clouds wider than 1800" are not
searched), moving like the nearest clone (vector rate within 1.5"/h) and fitting jointly with the arc (rms <= 0.2",
tracklet residuals <= 0.5"). The same test on the ITF shifted by +-0.25 deg gives the chance level. A hit is a night to
verify on images (or with a second tracklet), not evidence by itself, and a tracklet of another observer never counts
as a confirmation of your object.
"""
import gzip
import math
from pathlib import Path

import numpy as np

from . import orbit

CAP = 1800.0                                       # arcsec
SHIFTS = ((0.0, 0.0), (0.25, 0.25), (-0.25, -0.25))


def _mjd(y, m, d):
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045 - 2400001


def load(path, exclude=(), since=2003):
    """Tracklets of the ITF file ``path`` (.txt or .txt.gz): dict(trk, stn, t (MJD of the first point), ra, dec, pts (object array of
    (n, 3) mjd, ra, dec), mag). ``exclude``: trkSubs to leave out (your own submissions are not independent)."""
    path = Path(path)
    npz = path.with_name(path.name.split(".")[0] + "_tracklets.npz")
    if npz.exists() and npz.stat().st_mtime >= path.stat().st_mtime and not exclude:
        z = np.load(npz)                                         # never unpickle a file found next to the input
        if "off" in z.files:
            z = {k: z[k] for k in z.files}
            z["pts"] = _ragged(np.split(z.pop("flat"), z.pop("off")[1:-1]))
            return z
    T = {}
    with (gzip.open(path, "rt", errors="replace") if path.suffix == ".gz" else open(path, errors="replace")) as f:
        for ln in f:
            if len(ln) < 80 or ln[14] not in "CcBVSsX":
                continue
            trk = ln[5:12].strip()
            if not trk or trk in exclude:
                continue
            try:
                y, m, d = int(ln[15:19]), int(ln[20:22]), float(ln[23:32])
                ra = 15 * (float(ln[32:34]) + float(ln[35:37]) / 60 + float(ln[38:44]) / 3600)
                de = (-1 if ln[44] == "-" else 1) * (float(ln[45:47]) + float(ln[48:50]) / 60 + float(ln[51:56]) / 3600)
            except ValueError:
                continue
            if y >= since:
                T.setdefault((trk, ln[77:80]), []).append((_mjd(y, m, d), ra, de, ln[65:71].strip()))
    K, P, M = [], [], []
    for (trk, stn), v in T.items():
        v.sort()
        g = [v[0]]
        for p in v[1:] + [None]:
            if p is None or p[0] - g[-1][0] > 0.5:                   # one group = one night of one station
                h = (g[-1][0] - g[0][0]) * 24
                if len(g) >= 2 and h >= 0.15:
                    cd = math.cos(math.radians(g[0][2]))
                    if math.hypot((g[-1][1] - g[0][1]) * cd, g[-1][2] - g[0][2]) * 3600 / h < 25:
                        K.append((trk, stn))
                        P.append(np.array([q[:3] for q in g]))
                        M.append(g[0][3])
                g = []
            if p is not None:
                g.append(p)
    z = dict(trk=np.array([k[0] for k in K], str), stn=np.array([k[1] for k in K], str), t=np.array([p[0, 0] for p in P], float),
             ra=np.array([p[0, 1] for p in P], float), dec=np.array([p[0, 2] for p in P], float), mag=np.array(M, str))
    if not exclude:                                                       # ragged points as one array + offsets
        np.savez(npz, **z, flat=np.vstack(P) if P else np.empty((0, 3)), off=np.cumsum([0] + [len(p) for p in P]))
    z["pts"] = _ragged(P)
    return z


def _ragged(parts):
    """Object array of the (n_i, 3) point arrays (a plain assignment would stack equal-length tracklets)."""
    pts = np.empty(len(parts), dtype=object)
    for k, p in enumerate(parts):
        pts[k] = p
    return pts


def _site(stn):
    try:
        orbit.site_constants(stn)
        return stn
    except Exception:
        return "500"


def search(arc, Z, samples=2000, r_min=5.0, r_max=200.0):
    """ITF tracklets ``Z`` (from ``load``) that may be the object of ``arc`` (orbit.Arc). -> dict(hits: [dict(trk, stn, mjd, n,
    mag, rms, res_max, clone_sep, ext, dv)], controls: [number of hits on each shifted ITF], in_cloud, searched, fits,
    unconverged: [trk]). A joint fit that fails (no bound orbit, or an error) is unconverged: that tracklet is undecided, not
    a non-hit (survey, 22 Nov 2026: capped fits had been read as no match)."""
    o = orbit.fit(arc, r_min, r_max)
    if o is None or not len(Z["t"]):
        return dict(hits=[], controls=[0] * (len(SHIFTS) - 1), in_cloud=0, searched=0, fits=0, unconverged=[], orbit=o is not None)
    S = orbit.sample(arc, o, samples)
    T = Z["t"]
    tg = np.linspace(T.min(), T.max(), 300)
    Rg, Dg = orbit.predict(S[::10], o.t0, tg, "500")
    e = np.interp(T, tg, np.array([max(orbit.extent(Rg[:, j], Dg[:, j])) for j in range(len(tg))]))
    R0, D0 = (x[0] for x in orbit.predict(S[:1], o.t0, T, "500"))
    tr, own = np.asarray(arc.mjd, float), set(arc.site)
    res, in_cloud, fits, unconv = [], 0, 0, []
    for si, (sa, sd) in enumerate(SHIFTS):
        dec = Z["dec"] + sd
        cd = np.cos(np.radians(dec))
        sep = np.hypot(((Z["ra"] + sa / cd - R0 + 180) % 360 - 180) * cd, dec - D0) * 3600
        cand = np.flatnonzero((e <= CAP) & (sep < e + 120))
        if si == 0:
            in_cloud = len(cand)
        hits = []
        for k in cand:
            p = np.array(Z["pts"][k], float).copy()
            stn = str(Z["stn"][k])
            if stn in own and np.abs(tr - p[0, 0]).min() < 0.6:
                continue                                              # the same station and night: the same data
            p[:, 2] += sd
            p[:, 1] += sa / math.cos(math.radians(p[0, 2]))
            c0, st = math.cos(math.radians(p[0, 2])), _site(stn)
            Rc, Dc = orbit.predict(S, o.t0, p[[0, -1], 0], st)
            d0 = np.hypot((Rc[:, 0] - p[0, 1]) * c0, Dc[:, 0] - p[0, 2]) * 3600
            b, h = int(np.argmin(d0)), (p[-1, 0] - p[0, 0]) * 24
            dv = math.hypot(((Rc[b, 1] - Rc[b, 0]) - (p[-1, 1] - p[0, 1])) * c0, (Dc[b, 1] - Dc[b, 0]) - (p[-1, 2] - p[0, 2])) * 3600 / h
            if dv > 1.5:
                continue
            fits += si == 0
            try:
                o2 = orbit.fit(arc.extend(list(p[:, 0]), list(p[:, 1]), list(p[:, 2]), [0.15] * len(p), [st] * len(p)), r_min, r_max)
            except Exception:
                o2 = None
            if o2 is None:
                if si == 0:
                    unconv.append(str(Z["trk"][k]))
                continue
            rr = np.hypot(*o2.residuals.T)
            rms = float(np.sqrt(np.mean(rr ** 2)))
            if rms <= 0.2 and rr[len(tr):].max() <= 0.5:
                hits.append(dict(trk=str(Z["trk"][k]), stn=stn, mjd=float(p[0, 0]), n=len(p), mag=str(Z["mag"][k]), rms=rms,
                                 res_max=float(rr[len(tr):].max()), clone_sep=float(d0[b]), ext=float(e[k]), dv=dv))
        res.append(hits)
    return dict(hits=res[0], controls=[len(h) for h in res[1:]], in_cloud=in_cloud, searched=int((e <= CAP).sum()), fits=fits,
                unconverged=unconv, orbit=True)
