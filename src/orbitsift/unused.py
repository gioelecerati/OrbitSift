"""The unused-exposure test (``orbitsift unused``): is the object on archival exposures that no fit has used?

Positions enter a fit only while it stays consistent, so small residuals and blind predictions of left-out nights are
conditioned on that selection. This test measures where the orbit puts the object on every public DECam exposure of
the NSC DR2 era (2012-2019) that covers it and contributes no position: forced PSF S/N with the centroid FIXED at the
prediction (``extend.forced_snr``), and the same at 32 control positions shifted by 60-120" (``extend.CONTROLS``,
the same shift on every exposure). Rules (fixed on 30 designated TNOs and their controls before candidates were looked
at): an exposure is eligible if the prediction falls on it, its depth (depth95 + colour) is >= 0.3 mag fainter than the
expected magnitude, no input observation is within exptime/2 + 5 s of it, and the 95% extent of the orbit clones there is
<= 3"; then, per object, with N eligible exposures measured, f_det the fraction with S/N >= 3 and the depth-weighted
stack S/N = sum(w s) / sqrt(sum w^2), w = 10^(0.4 margin):
  pass          N >= 3, f_det >= 0.5 and stack >= 5
  fail          N >= 3, f_det <= 0.2 and stack < 3
  inconclusive  otherwise.
The same statistics on each control track give the false-pass rate. Measured on the survey: 30 of 30 truth objects and
12 of 1663 control tracks (0.7%) pass. The test shows flux at the predicted places; it does not by itself prove that the
flux is one moving body.
"""
import numpy as np

from . import catalog, extend, orbit, tiles

COLOUR = {"g": 0.45, "r": -0.30, "i": -0.60, "z": -0.75, "Y": -0.80, "VR": -0.15}    # band - V of a typical TNO
MARGIN_MIN, EXT_MAX, FIELD = 0.3, 3.0, 0.95                                         # mag, arcsec, deg


def eligible(S, t0, V, used_mjd, start="2012-09-01", end="2019-12-31", site="W84", step_days=30.0):
    """Exposures of the NSC DR2 table along the predicted track that pass the eligibility rules.
    S: orbit samples (nominal first) at t0 JD TDB; V: expected V; used_mjd: UTC MJDs of every input observation.
    -> list of dict(name, mid, exptime, filt, margin, ext95, ra, dec)."""
    from astropy.time import Time
    m0, m1 = Time(start).mjd, Time(end).mjd
    days = np.arange(m0, m1 + step_days, step_days)
    ra, dec = orbit.predict(S[:1], t0, days, site)
    ts = {tiles.tile(a, d)["id"]: tiles.tile(a, d) for a, d in zip(ra[0], dec[0])}
    ex = [catalog.exposures(t["box"]) for t in ts.values()]
    keys = ("name", "mjd", "ra", "dec", "filt", "exptime", "depth")
    E = {k: np.concatenate([e[k] for e in ex]) for k in keys} if ex else {k: np.zeros(0) for k in keys}
    _, u = np.unique(E["name"], return_index=True)
    E = {k: v[u] for k, v in E.items()}
    mid = E["mjd"] + E["exptime"] / 2 / 86400
    ok = (E["mjd"] >= m0) & (E["mjd"] <= m1) & np.array([str(n).startswith(("c4d", "tu")) for n in E["name"]], bool)   # tu: 2013-14 CP names
    used = np.asarray(used_mjd, float)
    if len(used):
        ok &= np.min(np.abs(mid[:, None] - used[None]), 1) * 86400 > E["exptime"] / 2 + 5
    out = []
    for j in np.flatnonzero(ok):
        R, D = orbit.predict(S, t0, np.array([mid[j]]), site)
        if np.degrees(np.arccos(np.clip(orbit.unit(R[0, 0], D[0, 0]) @ orbit.unit(E["ra"][j], E["dec"][j]), -1, 1))) > FIELD:
            continue
        ext95 = orbit.extent(R[:, 0], D[:, 0])[0] if len(R) > 2 else 0.0
        f = str(E["filt"][j]).split()[0]
        margin = float(E["depth"][j]) - (V + COLOUR.get(f, 0.0))
        if ext95 <= EXT_MAX and margin >= MARGIN_MIN:
            out.append(dict(name=str(E["name"][j]), mid=float(mid[j]), exptime=float(E["exptime"][j]), filt=f, margin=margin,
                            ext95=ext95, ra=float(R[0, 0]), dec=float(D[0, 0])))
    return out


def measure(x, outdir):
    """Fixed-centroid forced S/N at the prediction and at the 32 control offsets on the exposure ``x`` (from ``eligible``):
    the CCD is cut from the NOIRLab archive -> dict(snr, ctl (32,), status: ok | masked | off)."""
    from .archives import noirlab
    c = np.cos(np.radians(x["dec"]))
    P = np.r_[[(0.0, 0.0)], extend.CONTROLS[:32]]
    A, D = x["ra"] + P[:, 0] / 3600 / c, x["dec"] + P[:, 1] / 3600
    e = dict(archive="noirlab", inst="DECam", id=x["name"][:17], mjd=x["mid"] - x["exptime"] / 2 / 86400, exptime=x["exptime"], by_id=True)
    s = [None] * len(P)
    for p in noirlab.fetch(e, lambda m, site: (A, D), outdir):
        fr = extend.Frame(str(p), x["ra"], x["dec"])
        for j in range(len(P)):
            if s[j] is None:
                px, py = fr.sky2pix(np.array([A[j]]), np.array([D[j]]))
                if 0 <= px[0] < fr.r.shape[1] and 0 <= py[0] < fr.r.shape[0]:
                    v = extend.forced_snr(fr, A[j], D[j])
                    s[j] = np.nan if v is None else float(v)
        fr.drop_maps()
    snr = s[0]
    status = "off" if snr is None else ("masked" if not np.isfinite(snr) else "ok")
    return dict(snr=None if status != "ok" else snr, ctl=np.array([np.nan if v is None else v for v in s[1:]], float), status=status)


def verdict(snr, margin):
    """Per object (or control track): S/N on N exposures with their depth margins -> dict(n, f_det, stack, verdict)."""
    s, m = np.asarray(snr, float), np.asarray(margin, float)
    k = np.isfinite(s)
    s, m = s[k], m[k]
    n = len(s)
    if not n:
        return dict(n=0, f_det=None, stack=None, verdict="inconclusive")
    w = 10 ** (0.4 * m)
    f, st = float((s >= 3).mean()), float((w * s).sum() / np.sqrt((w ** 2).sum()))
    v = "pass" if n >= 3 and f >= 0.5 and st >= 5 else "fail" if n >= 3 and f <= 0.2 and st < 3 else "inconclusive"
    return dict(n=n, f_det=f, stack=st, verdict=v)


def summarize(rows):
    """rows: [dict(eligible fields + measure fields)] -> dict(object verdict, controls: passes / tracks)."""
    ok = [r for r in rows if r["status"] == "ok"]
    obj = verdict([r["snr"] for r in ok], [r["margin"] for r in ok])
    ctl = [verdict([r["ctl"][j] for r in ok], [r["margin"] for r in ok]) for j in range(32)] if ok else []
    return dict(obj, controls_pass=sum(c["verdict"] == "pass" for c in ctl), controls=len(ctl),
                exposures_measured=len(ok), masked=sum(r["status"] == "masked" for r in rows), off=sum(r["status"] == "off" for r in rows))
