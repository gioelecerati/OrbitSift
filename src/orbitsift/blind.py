"""Blind search for moving sources on registered frames, sealed before a prediction is opened (``orbitsift blindcheck``).

A field is a set of frames on one pixel grid with one WCS: a FITS cube (primary HDU n x ny x nx, a table HDU with the
mid-exposure UTC MJD in ``MJD_UTC``/``MJD_MID``/``MJD`` and optionally ``FILTER``), or a directory of 2-D FITS frames
(``MJD-MID``, else ``MJD-OBS``/``DATE-OBS`` + ``EXPTIME``/2). Steps, for every field:

1. ``prepare``: background and noise maps (``extract.background_map``), frames in sigma units; difference frames (each
   minus the scaled median of the other frames of its filter: the static sky goes); a mask of static sources; the PSF
   width of each frame from the static sources (``images.gauss_fit``).
2. Three searches: ``stack_search`` (median shift-and-stack of the difference frames on a grid of total displacements,
   every direction, faint movers), ``link_search`` (single-frame detections, ``extract.detect``, that are not static,
   linked along straight lines: bright and fast movers), ``slow_search`` (a straight-line fit to every source of the
   median frame: slow movers that look static to the others).
3. ``measure``: each candidate's rate refined on stacked stamps, a fixed-width Gaussian fit in every frame, a
   straight-line fit with 3-sigma rejection, the WCS position of every frame, the position at the mean time of the
   used frames with its uncertainty, and the stack S/N of the first and second half of the frames.
4. ``inject``: synthetic movers added to the difference frames at a few peak S/N per frame, found again by the stack
   at their rate: the completeness of the search.
5. ``seal``: the notes (tracks, weak candidates, completeness, parameters, the input files' sha256) are written with
   their own sha256 BEFORE any prediction is read. ``compare`` refuses notes that changed after sealing and gives the
   measured-minus-predicted offsets of every track against an ephemeris file (``utc`` or ``mjd``, ``ra``, ``dec``).

Nothing here touches the network. Pixel positions are 0-based; rates are on the sky ["/h], RA rate times cos(Dec).
"""
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from . import __version__, extract, images

PAR = dict(bright=50.0, mesh=32, vmin=1.0, vmax=50.0, step_px=2.0, snr=5.0, link_vmax=150.0, link_nsig=4.5, min_frames=4,
           slow_sig=5.0, inj_levels=(1.0, 1.5, 2.0, 3.0), inj_n=10, seed=1)


# ---------------------------------------------------------------- input
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _mid(H):
    """Mid-exposure UTC MJD of a frame header."""
    from astropy.time import Time
    if "MJD-MID" in H:
        return float(H["MJD-MID"])
    t0 = float(H["MJD-OBS"]) if "MJD-OBS" in H else float(Time(str(H["DATE-OBS"]), scale="utc").mjd)
    return t0 + float(H.get("EXPTIME", 0.0)) / 2 / 86400


def load_field(path):
    """A FITS cube with a time table, or a directory of 2-D frames -> dict(name, im (n, ny, nx), mjd, filt, wcs, files)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.name.endswith((".fits", ".fit", ".fits.fz", ".fits.gz")))
        ims, mjd, filt, wcs = [], [], [], None
        for f in files:
            with fits.open(f) as h:
                hdu = next(x for x in h if x.data is not None and x.data.ndim == 2)
                ims.append(hdu.data.astype(float))
                mjd.append(_mid(hdu.header))
                filt.append(str(hdu.header.get("FILTER", "")).strip())
                wcs = wcs or WCS(hdu.header).celestial
        if len({i.shape for i in ims}) != 1:
            raise ValueError(f"{path}: frames of different sizes (they must be registered on one grid)")
        im = np.array(ims)
    else:
        files = [p]
        with fits.open(p) as h:
            im = h[0].data.astype(float)
            if im.ndim != 3:
                raise ValueError(f"{path}: the primary HDU is not a cube (n, ny, nx); give a directory of frames instead")
            wcs = WCS(h[0].header).celestial
            t = next(x for x in h[1:] if hasattr(x, "columns"))
            col = next((c for c in ("MJD_UTC", "MJD_MID", "MJD") if c in t.columns.names), None)
            if col is None:
                raise ValueError(f"{path}: the table has no MJD_UTC / MJD_MID / MJD column (mid-exposure UTC)")
            mjd = [float(x) for x in t.data[col]]
            filt = [str(x).strip() for x in t.data["FILTER"]] if "FILTER" in t.columns.names else [""] * len(mjd)
    o = np.argsort(mjd)
    return dict(name=p.name.split(".")[0], im=im[o], mjd=np.asarray(mjd)[o], filt=[filt[k] for k in o], wcs=wcs,
                files=[dict(path=str(f), sha256=_sha(f)) for f in files])


def jacobian(wcs, shape):
    """2x2 arcsec per px at the centre: columns d(East, North)/dx and /dy."""
    cy, cx = (shape[0] - 1) / 2, (shape[1] - 1) / 2
    a = wcs.pixel_to_world_values([cx - .5, cx + .5, cx, cx], [cy, cy, cy - .5, cy + .5])
    ra, de = np.asarray(a[0]), np.asarray(a[1])
    cd = math.cos(math.radians(de.mean()))
    dE = ((ra[[1, 3]] - ra[[0, 2]] + 180) % 360 - 180) * cd * 3600
    return np.array([dE, (de[[1, 3]] - de[[0, 2]]) * 3600])


# ---------------------------------------------------------------- preparation
def prepare(F, par=PAR):
    im = F["im"]
    n = len(im)
    bad = ~np.isfinite(im)
    norm = np.zeros_like(im)
    for k in range(n):
        back, noise = extract.background_map(im[k], bad[k], par["mesh"])
        norm[k] = np.where(bad[k], 0.0, (im[k] - back) / noise)
    diff = np.zeros_like(norm)
    filt = np.array(F["filt"])
    for k in range(n):
        same = [j for j in np.nonzero(filt == filt[k])[0] if j != k]
        ref = np.median(norm[same if len(same) >= 2 else [j for j in range(n) if j != k]], 0)
        m = ref > 5
        diff[k] = norm[k] - (np.sum(norm[k][m] * ref[m]) / np.sum(ref[m] ** 2) if m.any() else 1.0) * ref
    med = nd.gaussian_filter(np.median(norm, 0), 1.0)
    med /= 1.4826 * np.median(np.abs(med - np.median(med)))
    t = (F["mjd"] - F["mjd"].mean()) * 24
    J = jacobian(F["wcs"], im.shape[1:])
    F.update(norm=norm, diff=diff, med=med, mask=nd.binary_dilation(med > 4, iterations=3), tc=t, J=J, Ji=np.linalg.inv(J),
             bright=nd.binary_dilation(med > par["bright"], iterations=3),
             ps=float(math.sqrt(abs(np.linalg.det(J)))), bad=bad)
    F["psf"] = psf_sigmas(F)
    return F


def psf_sigmas(F, default=1.5):
    """Gaussian sigma [px] of each frame: median over the bright isolated static sources."""
    med = F["med"]
    pk = np.argwhere((med == nd.maximum_filter(med, 9)) & (med > 15))
    out = []
    for k, d in enumerate(F["norm"]):
        s = []
        for y, x in pk[:40]:
            st, o = images.stamp(d, x, y, 7)
            if st is None:
                continue
            try:
                with np.errstate(invalid="ignore"):
                    p, _, _ = images.gauss_fit(st, x - o[0], y - o[1], 1.5, 1.0, free_s=True, R=6)
            except Exception:
                continue
            if 0.5 < abs(p[3]) < 6 and abs(p[1] - (x - o[0])) < 2:
                s.append(abs(p[3]))
        out.append(float(np.median(s)) if s else default)
    return out


def stack_input(F, diff=None, mask=True):
    """Difference frames clipped, smoothed (sigma 1 px) and, for the search, with the static sources set to 0 (the
    stamps of ``measure`` keep them: a slow mover sits on its own mask)."""
    d = np.clip(F["diff"] if diff is None else diff, -5, 8)
    d = np.array([nd.gaussian_filter(x, 1.0) for x in d])
    if mask:
        d[:, F["mask"]] = 0.0
    return d


def rates(F, par=PAR):
    """Grid of rates [px/h]: total displacements over the sequence in steps of ``step_px``, |rate| in [vmin, vmax]."""
    L = np.ptp(F["tc"])
    D = par["vmax"] / F["ps"] * L
    g = np.arange(-math.floor(D / par["step_px"]), math.floor(D / par["step_px"]) + 1) * par["step_px"] / L
    vx, vy = np.meshgrid(g, g)
    v = np.c_[vx.ravel(), vy.ravel()]
    sky = np.hypot(*(F["J"] @ v.T))
    return v[(sky >= par["vmin"]) & (sky <= par["vmax"])]


def _stack(d, tc, vx, vy):
    """Median of the frames rolled by the integer shifts of rate (vx, vy) [px/h]; valid core margin [px]."""
    sx, sy = np.round(vx * tc).astype(int), np.round(vy * tc).astype(int)
    st = np.median([np.roll(d[k], (-sy[k], -sx[k]), (0, 1)) for k in range(len(d))], 0)
    return st, int(max(np.abs(sx).max(), np.abs(sy).max())) + 6


def stack_search(F, d, par=PAR, v=None, per_rate=3):
    """Peaks of the shift-and-stack over the rate grid -> list of (snr, vx, vy, x, y) at the mean time."""
    out = []
    for vx, vy in (rates(F, par) if v is None else v):
        st, m = _stack(d, F["tc"], vx, vy)
        if 2 * m >= min(st.shape) - 10:
            continue
        core = st[m:-m, m:-m].copy()
        sg = _noise(core)
        if not sg > 0:
            continue
        for _ in range(per_rate):
            y, x = np.unravel_index(np.argmax(core), core.shape)
            if core[y, x] < par["snr"] * sg:
                break
            out.append((float(core[y, x] / sg), float(vx), float(vy), float(x + m), float(y + m)))
            core[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5] = -np.inf
    return _dedupe(out)


def _noise(a):
    """Robust sigma of a stack, without the pixels that are exactly 0 (masked static sources)."""
    a = a[(a != 0) & np.isfinite(a)]
    return 1.4826 * float(np.median(np.abs(a - np.median(a)))) if a.size > 20 else 0.0


def _dedupe(c, r=4.0):
    keep = []
    for p in sorted(c, key=lambda q: -q[0]):
        if not any(abs(p[3] - q[3]) < r and abs(p[4] - q[4]) < r for q in keep):
            keep.append(p)
    return keep


def link_search(F, par=PAR, max_transients=600):
    """Single-frame detections that are not static, linked along straight lines -> (n frames, vx, vy, x, y), note."""
    n, tc = len(F["norm"]), F["tc"]
    det = []
    for k in range(n):
        x, y, *_ = extract.detect(F["norm"][k], F["bad"][k], par["link_nsig"], par["mesh"])
        det += [(k, a, b) for a, b in zip(x, y)]
    det = np.array(det).reshape(-1, 3)
    need = max(2, math.ceil(0.4 * (n - 1)))
    static = np.array([len(set(det[(det[:, 0] != k) & (np.hypot(det[:, 1] - x, det[:, 2] - y) < 2), 0])) >= need
                       for k, x, y in det], bool) if len(det) else np.zeros(0, bool)
    tr = det[~static]
    if len(tr) > max_transients:
        return [], f"{len(tr)} transient detections: linking skipped (more than {max_transients})"
    out = []
    for i in range(len(tr)):
        for j in range(i + 1, len(tr)):
            A, B = tr[i], tr[j]
            if A[0] == B[0]:
                continue
            dt = tc[int(B[0])] - tc[int(A[0])]
            vx, vy = (B[1] - A[1]) / dt, (B[2] - A[2]) / dt
            sky = np.hypot(*(F["J"] @ [vx, vy]))
            if not par["vmin"] <= sky <= par["link_vmax"]:
                continue
            px = A[1] + vx * (tc[tr[:, 0].astype(int)] - tc[int(A[0])])
            py = A[2] + vy * (tc[tr[:, 0].astype(int)] - tc[int(A[0])])
            sup = set(tr[np.hypot(tr[:, 1] - px, tr[:, 2] - py) < 1.5, 0].astype(int))
            if len(sup) >= par["min_frames"]:
                out.append((float(len(sup)), float(vx), float(vy), float(A[1] - vx * tc[int(A[0])]), float(A[2] - vy * tc[int(A[0])])))
    return _dedupe(out), f"{len(det)} detections, {int(static.sum())} static, {len(tr)} transient"


def line(t, x, y, floor):
    """Straight line x(t), y(t) with 3-sigma rejection (sigma: robust, at least ``floor`` px) -> (cx, cy, used)."""
    use = np.ones(len(t), bool)
    for _ in range(5):
        A = np.c_[np.ones(use.sum()), t[use]]
        cx, cy = np.linalg.lstsq(A, x[use], rcond=None)[0], np.linalg.lstsq(A, y[use], rcond=None)[0]
        res = np.hypot(x - cx[0] - cx[1] * t, y - cy[0] - cy[1] * t)
        new = res < 3 * max(1.4826 * np.median(res[use]), floor)
        if new.sum() < 3 or (new == use).all():
            break
        use = new
    return cx, cy, use


def frame_positions(F, k, x, y, h=6, tol=2.0, arr="norm"):
    """Fixed-width Gaussian fit in frame k (``arr``: "norm" background removed, "diff" static sky removed) near (x, y)
    -> (x, y, ex, ey, snr) or None (moved more than ``tol`` px)."""
    st, o = images.stamp(F[arr][k], x, y, h)
    if st is None:
        return None
    try:
        with np.errstate(invalid="ignore"):
            p, e, _ = images.gauss_fit(st, x - o[0], y - o[1], F["psf"][k], 1.0, R=4)
    except Exception:
        return None
    if not (p[0] > 0 and math.hypot(p[1] - (x - o[0]), p[2] - (y - o[1])) < tol and np.isfinite(e).all()):
        return None
    return p[1] + o[0], p[2] + o[1], e[1], e[2], p[0] / e[0]


def slow_search(F, par=PAR):
    """A straight-line fit to every source of the median frame -> (significance, vx, vy, x, y) of the moving ones."""
    med, tc = F["med"], F["tc"]
    out = []
    for y, x in np.argwhere((med == nd.maximum_filter(med, 7)) & (med > 6)):
        P = [(tc[k],) + q[:2] for k in range(len(tc)) if (q := frame_positions(F, k, x, y, h=8, tol=5.0, arr="norm")) is not None]
        if len(P) < max(par["min_frames"], 0.75 * len(tc)):
            continue
        P = np.array(P)
        cx, cy, use = line(P[:, 0], P[:, 1], P[:, 2], 0.05 / F["ps"])
        P = P[use]
        if len(P) < max(par["min_frames"], 0.75 * len(tc)):
            continue
        rms = math.hypot(np.std(P[:, 1] - cx[0] - cx[1] * P[:, 0]), np.std(P[:, 2] - cy[0] - cy[1] * P[:, 0]))
        sv = rms / math.sqrt(len(P)) / max(np.std(P[:, 0]), 1e-9)
        v = math.hypot(cx[1], cy[1])
        if sv > 0 and v / sv >= par["slow_sig"] and np.hypot(*(F["J"] @ [cx[1], cy[1]])) >= par["vmin"] / 2:
            out.append((float(v / sv), float(cx[1]), float(cy[1]), float(cx[0]), float(cy[0])))
    return _dedupe(out)


# ---------------------------------------------------------------- measurement
def _stamp_stack(d, tc, x, y, vx, vy, frames, h=12):
    """Median of stamps centred on the moving position (sub-pixel shifts) -> S/N of the peak within 3 px of the centre."""
    S = []
    for k in frames:
        px, py = x + vx * tc[k], y + vy * tc[k]
        st, o = images.stamp(d[k], px, py, h + 1)
        if st is not None:
            S.append(nd.shift(st, (o[1] + h + 1 - py, o[0] + h + 1 - px), order=1)[1:-1, 1:-1])
    if len(S) < 2:
        return 0.0
    st = np.median(S, 0)
    yy, xx = np.mgrid[:st.shape[0], :st.shape[1]]
    r = np.hypot(xx - h, yy - h)
    sg = _noise(st[r > 5])
    return float(st[r <= 3].max() / sg) if sg > 0 else 0.0


def _frames(F, x, y, vx, vy):
    """Frames where a source (S/N >= 3) sits on the moving position -> {k: (x, y, ex, ey, snr)}: fitted on the frame
    (background removed), else on the difference frame (a static source nearby pulled the first fit away). Never on
    a bright static source (median frame above ``bright`` sigma: saturated cores and bleeds change from frame to frame)."""
    P = {}
    ny, nx = F["bright"].shape
    for k, t in enumerate(F["tc"]):
        px, py = x + vx * t, y + vy * t
        if F["bright"][min(max(int(round(py)), 0), ny - 1), min(max(int(round(px)), 0), nx - 1)]:
            continue
        for arr in ("norm", "diff"):
            q = frame_positions(F, k, px, py, arr=arr)
            if q is not None and q[4] >= 3:
                P[k] = q
                break
    return P


def need_frames(n, par=PAR):
    """Frames a track must be measured on: two thirds of the sequence, at least ``min_frames``."""
    return max(par["min_frames"], math.ceil(2 * n / 3))


def measure(F, d, c, par=PAR):
    """A candidate (score, vx, vy, x, y) -> its track dict (status 'track' or 'weak'), or None when it is seen on fewer
    than half the frames it needs. 'track': measured on ``need_frames`` frames, both halves of the frames stack to S/N 4,
    median forced S/N 3 on the difference frames."""
    tc, n = F["tc"], len(F["tc"])
    _, vx, vy, x, y = c
    need = need_frames(n, par)
    if len(_frames(F, x, y, vx, vy)) < need / 2:
        return None
    L = max(np.ptp(tc), 1e-6)
    for half, step in ((2, 1.0), (0.5, 0.5)):                      # rate refined on stamp stacks: 1 px, then 0.5 px
        snr, vx, vy = max(((_stamp_stack(d, tc, x, y, vx + a / L, vy + b / L, range(n)), vx + a / L, vy + b / L)
                           for a in np.arange(-half, half + .01, step) for b in np.arange(-half, half + .01, step)),
                          key=lambda q: q[0])
    P = _frames(F, x, y, vx, vy)
    for _ in range(2):                                             # the frames again along the fitted line
        if len(P) < max(3, need / 2):
            return None
        ks = np.array(sorted(P))
        X = np.array([P[k] for k in ks])
        cx, cy, use = line(tc[ks], X[:, 0], X[:, 1], 0.15 / F["ps"])
        Q = _frames(F, cx[0], cy[0], cx[1], cy[1])
        if set(Q) <= set(P):
            break
        P = Q
    wcs = F["wcs"]
    rx, ry = X[:, 0] - (cx[0] + cx[1] * tc[ks]), X[:, 1] - (cy[0] + cy[1] * tc[ks])
    rE, rN = F["J"] @ np.vstack([rx, ry])
    tm = float(tc[ks[use]].mean())
    ra0, de0 = (float(v) for v in wcs.pixel_to_world_values(cx[0] + cx[1] * tm, cy[0] + cy[1] * tm))
    nu = int(use.sum())
    rms_e, rms_n = (float(np.sqrt(np.sum(r[use] ** 2) / max(nu - 2, 1))) for r in (rE, rN))
    vE, vN = F["J"] @ [cx[1], cy[1]]
    half = [ks[use][:nu // 2], ks[use][nu // 2:]]
    halves = [_stamp_stack(d, tc, cx[0], cy[0], cx[1], cy[1], h) for h in half]
    mjd_m = float(F["mjd"].mean() + tm / 24)
    frames = []
    for j, k in enumerate(ks):
        a, b = wcs.pixel_to_world_values(X[j, 0], X[j, 1])
        frames.append(dict(k=int(k), utc=_utc(F["mjd"][k]), mjd=float(F["mjd"][k]), filt=F["filt"][k], x=float(X[j, 0]),
                           y=float(X[j, 1]), ra=float(a), dec=float(b), snr=float(X[j, 4]), resid_ra=float(rE[j]),
                           resid_dec=float(rN[j]), used=bool(use[j])))
    dsnr = []                                                      # forced S/N on the difference frames: a static
    for j in np.nonzero(use)[0]:                                   # streak (bleed trail, bad row) fits along any rate
        st, o = images.stamp(F["diff"][ks[j]], X[j, 0], X[j, 1], 8)  # but is gone once the static sky is removed
        if st is not None:
            f, e = images.psf_flux(st, X[j, 0] - o[0], X[j, 1] - o[1], F["psf"][ks[j]], 1.0)
            dsnr.append(f / e)
    diff_snr = float(np.median(dsnr)) if dsnr else 0.0
    ok = nu >= need and min(halves) >= 4 and diff_snr >= 3
    return dict(field=F["name"], status="track" if ok else "weak", utc_mean=_utc(mjd_m), mjd_mean=mjd_m, ra=ra0, dec=de0,
                sigma_ra=rms_e / math.sqrt(nu), sigma_dec=rms_n / math.sqrt(nu), rate_ra=float(vE), rate_dec=float(vN),
                rate=float(math.hypot(vE, vN)), pa=float(math.degrees(math.atan2(vE, vN)) % 360), rms_ra=rms_e,
                rms_dec=rms_n, n_used=nu, n_frames=n, stack_snr=snr, halves_snr=halves, diff_snr=diff_snr,
                x_mid=float(cx[0] + cx[1] * tm), y_mid=float(cy[0] + cy[1] * tm), x0=float(cx[0]), y0=float(cy[0]),
                frames=frames)


def _utc(mjd):
    t = _dt.datetime(1858, 11, 17) + _dt.timedelta(days=float(mjd))
    return t.isoformat(timespec="milliseconds")


def inject(F, par=PAR):
    """Completeness of the whole chain: synthetic movers (Gaussian, peak S/N per frame = level) added to the frames, the
    stack at their rate, then ``measure``; recovered = measured as a 'track' within 2 px of where it was put."""
    rng = np.random.default_rng(par["seed"])
    V = rates(F, par)
    ny, nx = F["norm"].shape[1:]
    tc = F["tc"]
    yy, xx = np.mgrid[:ny, :nx]
    out = []
    for lev in par["inj_levels"]:
        hit, tried = 0, 0
        for _ in range(par["inj_n"]):
            vx, vy = V[rng.integers(len(V))]
            m = int(max(abs(vx), abs(vy)) * np.abs(tc).max()) + 12
            if 2 * m >= min(nx, ny) - 4:
                continue
            x0, y0 = rng.uniform(m, nx - m), rng.uniform(m, ny - m)
            add = np.array([lev * np.exp(-((xx - x0 - vx * t) ** 2 + (yy - y0 - vy * t) ** 2) / (2 * s * s))
                            for t, s in zip(tc, F["psf"])])
            G = dict(F, norm=F["norm"] + add, diff=F["diff"] + add)
            d = stack_input(G)
            st, mm = _stack(d, tc, vx, vy)
            core = st[mm:-mm, mm:-mm]
            sg = _noise(core)
            xi, yi = int(round(x0)), int(round(y0))
            box = st[yi - 3:yi + 4, xi - 3:xi + 4]
            j = np.unravel_index(np.argmax(box), box.shape)
            tried += 1
            if box[j] >= par["snr"] * sg:
                t = measure(G, stack_input(G, mask=False), (box[j] / sg, vx, vy, xi - 3 + j[1], yi - 3 + j[0]), par)
                hit += bool(t and t["status"] == "track" and math.hypot(t["x0"] - x0, t["y0"] - y0) < 2)
        out.append(dict(peak_snr_per_frame=lev, injected=tried, recovered=hit))
    return out


# ---------------------------------------------------------------- run, seal, compare
def run(paths, par=None, log=print):
    """Blind search of every field -> notes dict (not yet sealed)."""
    par = dict(PAR, **(par or {}))
    fields, tracks, weak = [], [], []
    for path in paths:
        F = prepare(load_field(path), par)
        d, du = stack_input(F), stack_input(F, mask=False)
        found = {"stack": stack_search(F, d, par), "slow": slow_search(F, par)}
        found["link"], note = link_search(F, par)
        cands = []
        for how, cs in found.items():
            for c in cs:
                t = measure(F, du, c, par)
                if t is None:
                    continue
                twin = next((u for u in cands if math.hypot(u["x0"] - t["x0"], u["y0"] - t["y0"]) < 3
                             and math.hypot(u["rate_ra"] - t["rate_ra"], u["rate_dec"] - t["rate_dec"]) < 3), None)
                if twin is None:
                    cands.append(dict(t, found_by=[how]))
                elif how not in twin["found_by"]:
                    twin["found_by"].append(how)
        comp = inject(F, par) if par["inj_n"] else []
        ny, nx = F["norm"].shape[1:]
        cra, cde = (float(v) for v in F["wcs"].pixel_to_world_values((nx - 1) / 2, (ny - 1) / 2))
        fields.append(dict(name=F["name"], files=F["files"], n_frames=len(F["mjd"]), utc_first=_utc(F["mjd"][0]),
                           utc_last=_utc(F["mjd"][-1]), ra=cra, dec=cde, nx=nx, ny=ny, pixscale=F["ps"],
                           psf_fwhm_arcsec=float(np.median(F["psf"]) * 2.3548 * F["ps"]), filters=sorted(set(F["filt"])),
                           frames=[dict(utc=_utc(m), mjd=float(m), filt=f) for m, f in zip(F["mjd"], F["filt"])],
                           wcs={k: v for k, v in F["wcs"].to_header().items()},
                           candidates={k: len(v) for k, v in found.items()}, link_note=note, completeness=comp))
        tracks += [c for c in cands if c["status"] == "track"]
        weak += sorted([c for c in cands if c["status"] == "weak"], key=lambda t: -t["stack_snr"])[:20]   # ponytail: top 20
        log(f"{F['name']}: {len(F['mjd'])} frames, candidates {fields[-1]['candidates']}, "
            f"{sum(c['status'] == 'track' for c in cands)} track(s), {sum(c['status'] == 'weak' for c in cands)} weak; "
            + ", ".join(f"{c['recovered']}/{c['injected']} at {c['peak_snr_per_frame']}" for c in comp))
    return dict(schema="orbitsift/blindcheck/1", orbitsift=__version__, params=par, fields=fields,
                tracks=sorted(tracks, key=lambda t: -t["stack_snr"]), weak=sorted(weak, key=lambda t: -t["stack_snr"]))


def seal(notes, path):
    """Write the notes and <path>.sha256 (hash, file name, UTC time): the record that they existed before a prediction."""
    notes = dict(notes, sealed_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    Path(path).write_text(json.dumps(notes, indent=1) + "\n")
    h = _sha(path)
    Path(str(path) + ".sha256").write_text(f"{h}  {Path(path).name}  {notes['sealed_utc']}\n")
    return h


def verify(path):
    """sha256 of the notes, or ValueError if they changed after sealing (or were never sealed)."""
    seal_file = Path(str(path) + ".sha256")
    if not seal_file.exists():
        raise ValueError(f"{path}: no {seal_file.name}: these notes were never sealed")
    want, h = seal_file.read_text().split()[0], _sha(path)
    if h != want:
        raise ValueError(f"{path}: sha256 {h[:16]}... differs from the seal {want[:16]}...: the notes changed after sealing")
    return h


def read_ephemeris(path):
    """CSV with a header: ra, dec [deg] and mjd (UTC) or utc (ISO) -> (mjd, ra, dec) sorted by time."""
    import csv
    from astropy.time import Time
    with open(path, newline="") as f:
        R = list(csv.DictReader(f))
    if not R or not {"ra", "dec"} <= set(R[0]):
        raise ValueError(f"{path}: needs a header with ra, dec and mjd or utc")
    mjd = [float(r["mjd"]) if r.get("mjd") else float(Time(r["utc"].rstrip("Z"), scale="utc").mjd) for r in R]
    o = np.argsort(mjd)
    return np.array(mjd)[o], np.array([float(r["ra"]) for r in R])[o], np.array([float(r["dec"]) for r in R])[o]


def _interp(E, mjd):
    t, ra, de = E
    if not (t[0] - 2e-5 <= mjd <= t[-1] + 2e-5):
        return None
    if len(t) == 1:
        return float(ra[0]), float(de[0])
    return float(np.interp(mjd, t, np.unwrap(ra, period=360)) % 360), float(np.interp(mjd, t, de))


def compare(notes_path, ephem_path, tol=2.0):
    """Measured minus predicted for every track and weak candidate of sealed notes (verified first)."""
    from astropy.wcs import WCS
    h = verify(notes_path)
    N = json.loads(Path(notes_path).read_text())
    E = read_ephemeris(ephem_path)
    out = []
    for t in N["tracks"] + N["weak"]:
        R = []
        for f in t["frames"]:
            p = _interp(E, f["mjd"])
            if p is None or not f["used"]:
                continue
            dra = ((f["ra"] - p[0] + 180) % 360 - 180) * math.cos(math.radians(f["dec"])) * 3600
            R.append(dict(k=f["k"], utc=f["utc"], dra=dra, ddec=(f["dec"] - p[1]) * 3600))
        if not R:
            continue
        a, b = np.array([r["dra"] for r in R]), np.array([r["ddec"] for r in R])
        p0, p1 = _interp(E, R[0] and t["frames"][0]["mjd"]), _interp(E, t["frames"][-1]["mjd"])
        prate = None
        if p0 and p1 and t["frames"][-1]["mjd"] > t["frames"][0]["mjd"]:
            dt = (t["frames"][-1]["mjd"] - t["frames"][0]["mjd"]) * 24
            prate = [((p1[0] - p0[0] + 180) % 360 - 180) * math.cos(math.radians(p0[1])) * 3600 / dt, (p1[1] - p0[1]) * 3600 / dt]
        out.append(dict(field=t["field"], status=t["status"], utc_mean=t["utc_mean"], rate=[t["rate_ra"], t["rate_dec"]],
                        predicted_rate=prate, n=len(R), mean_dra=float(a.mean()), mean_ddec=float(b.mean()),
                        mean_sep=float(np.hypot(a, b).mean()), rows=R))
    out.sort(key=lambda r: r["mean_sep"])
    where = []
    for F in N["fields"]:
        m = (F["frames"][0]["mjd"] + F["frames"][-1]["mjd"]) / 2
        p = _interp(E, m)
        if p is None:
            continue
        x, y = (float(v) for v in WCS(F["wcs"]).world_to_pixel_values(p[0], p[1]))
        where.append(dict(field=F["name"], x=x, y=y, inside=bool(0 <= x < F["nx"] and 0 <= y < F["ny"])))
    match = [r for r in out if r["mean_sep"] <= tol and r["status"] == "track"]
    verdict = "match" if len(match) == 1 else "ambiguous" if match else "no_match"
    return dict(verdict=verdict, notes_sha256=h, ephemeris=str(ephem_path), ephemeris_sha256=_sha(ephem_path), tol=tol,
                sealed_utc=N.get("sealed_utc"), predicted_in=where, tracks=out)
