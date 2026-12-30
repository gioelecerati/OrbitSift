"""Precovery in NSC DR2: look for the object's single-night detections on other nights, inside the
cloud of possible positions given by the orbit uncertainty samples.

1. ``coverage``: for every NSC DR2 exposure near the track, the fraction of orbit samples inside the
   field (P_in) and the detection probability P_det from the object's magnitude and the exposure
   depth; exposures with P_in x P_det > min_p are searched.
2. ``search``: single-night objects of those exposures that lie inside the cloud (within ``radius``"
   of a sample, or twice the local sample spacing + 2") with a compatible magnitude; each is refit
   together with the arc (kept if bound and rms < rms_max), then grown greedily with companions on
   other exposures that the refit orbit predicts within ``link_radius``".
"""
import numpy as np
from scipy.spatial import cKDTree

from . import catalog, orbit, tiles
from .orbit import extent, predict, unit

COLOUR = {"g": 0.9, "r": 0.0, "i": -0.25, "z": -0.4, "Y": -0.4, "VR": 0.2, "u": 2.5}   # typical TNO, relative to r


def mag_in(mags, band):
    """Expected magnitude in ``band`` from the observed per-band medians (TNO colours if unseen)."""
    return mags.get(band, mags.get("r", 22.6) + COLOUR.get(band, 0.0))


def p_detect(m, depth):
    """Detection probability at magnitude m for a 95%-completeness depth (0.9 = chip gaps and masks)."""
    return 0.9 / (1 + np.exp((m - depth) / 0.2))


def track_box(samples, t0, start=56170.0, end=58800.0, site="W84", pad=2.0):
    """RA/Dec box around the best orbit's track between two MJDs (default: NSC DR2 DECam era), padded
    by the cloud size and ``pad`` deg, then rounded out to whole degrees: the exposure query names 1 deg cells, not
    the track's edges."""
    mj = np.linspace(start, end, 60)
    RA, DE = predict(samples[:200], t0, mj, site)
    span = np.percentile(np.hypot((RA - RA[0] + 180) % 360 - 180, DE - DE[0]), 97.5)
    a = np.unwrap(np.radians(RA[0]))
    ra0, ra1 = np.degrees(a.min()), np.degrees(a.max())
    p = pad + span
    dp = p / np.cos(np.radians(min(89.0, max(abs(DE[0].min()), abs(DE[0].max())) + p)))
    return (float(np.floor(ra0 - dp)), float(np.ceil(ra1 + dp)), max(-90.0, float(np.floor(DE[0].min() - p))),
            min(90.0, float(np.ceil(DE[0].max() + p))))


def coverage(samples, t0, ex, mags, site="W84", fov=1.0):
    """Per exposure: mid time, P_in (fraction of samples within fov deg of the centre), P_det; plus the
    predicted sample positions RA, DE (n_samples, n_exposures). Only exposures with P_in > 0 kept."""
    mid = ex["mjd"] + ex["exptime"] / 2 / 86400
    RA, DE = predict(samples[:100], t0, mid, site)               # coarse pass
    d = np.degrees(np.arccos(np.clip((unit(RA, DE) * unit(ex["ra"], ex["dec"])[None]).sum(-1), -1, 1)))
    ix = np.flatnonzero((d < fov + 2).any(0))
    RA, DE = predict(samples, t0, mid[ix], site)
    d = np.degrees(np.arccos(np.clip((unit(RA, DE) * unit(ex["ra"][ix], ex["dec"][ix])[None]).sum(-1), -1, 1)))
    pin = (d < fov).mean(0)
    k = pin > 0
    ix = ix[k]
    pdet = np.array([p_detect(mag_in(mags, f), dp) for f, dp in zip(ex["filt"][ix], ex["depth"][ix])])
    return dict(ix=ix, mid=mid[ix], pin=pin[k], pdet=pdet, RA=RA[:, k], DE=DE[:, k])


def plan(arc, samples, mags, site="W84", min_p=0.02, fov=1.0, ex=None):
    """The exposures and catalogue tiles a ``search`` would use: dict(box, ex, cov, p, sel = searched
    exposures (indices into cov), todo = [(tile, expected detections)] best first). ``ex``: the exposure
    list of ``box`` if already loaded (else it is fetched, the only network use)."""
    t0 = arc.t0
    box = track_box(samples, t0, site=site)
    if ex is None:
        ex = catalog.exposures(box, margin=0.0)
    cov = coverage(samples, t0, ex, mags, site, fov)
    nights_arc = set(catalog.night(arc.mjd).tolist())
    night = catalog.night(cov["mid"])
    p = cov["pin"] * cov["pdet"]
    sel = np.flatnonzero((p > min_p) & ~np.isin(night, list(nights_arc)))
    # tiles touched by the in-field part of the cloud on the searched exposures
    want = {}
    for k in sel:
        e = cov["ix"][k]
        inf = unit(cov["RA"][:, k], cov["DE"][:, k]) @ unit(ex["ra"][e], ex["dec"][e]) > np.cos(np.radians(fov))
        for a, d in zip(cov["RA"][inf, k][::10], cov["DE"][inf, k][::10]):
            t = tiles.tile(a, d)
            _, w = want.get(t["id"], (t, 0.0))
            want[t["id"]] = (t, w + p[k])
    return dict(box=box, ex=ex, cov=cov, p=p, sel=sel, todo=sorted(want.values(), key=lambda x: -x[1]))


def search(arc, samples, mags, site="W84", min_p=0.02, radius=5.0, link_radius=4.0, rms_max=0.2, max_tiles=40,
           fov=1.0, log=print):
    """Full precovery search for one object; returns a result dict (see module docstring).
    arc: the reported observations (orbit.Arc); samples: (n, 6) at arc.t0; mags: {band: mag}."""
    P = plan(arc, samples, mags, site, min_p, fov)
    ex, cov, p, sel, todo = P["ex"], P["cov"], P["p"], P["sel"], P["todo"]
    log(f"exposures near the track: {len(ex['mjd'])}, cloud overlaps {len(cov['ix'])}, searched (P > {min_p}): {len(sel)}, "
        f"expected detections {p[sel].sum():.1f}")
    if len(todo) > max_tiles:
        log(f"cloud touches {len(todo)} tiles; searching the {max_tiles} with the most expected detections (--max-tiles)")
    parts = [catalog.orphan_arrays(t["box"]) for t, _ in todo[:max_tiles]]
    O = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]} if parts else \
        dict(id=np.zeros(0, str), static=np.zeros(0, bool), **{k: np.zeros(0) for k in catalog.ORPHAN_FLOATS})
    ix = np.fromiter(dict(zip(O["id"].tolist(), range(len(O["id"])))).values(), int)   # dict by id: first seen, last values
    ix = ix[(0.7 <= O["fwhm"][ix]) & (O["fwhm"][ix] <= 3.0) & (O["flags"][ix] < 4) & ~O["static"][ix]]   # = catalog.clean
    keep = {k: v[ix] for k, v in O.items()}
    om, ora, ode = keep["mjd"], keep["ra"] % 360, keep["dec"]
    own = catalog.row_exposure(keep, ex)                         # one exposure per row, else one detection counts 2-4 times
    so = np.argsort(own, kind="stable")
    owns = own[so]
    cands = []
    for k in sel:
        e = cov["ix"][k]
        j = so[np.searchsorted(owns, e):np.searchsorted(owns, e, "right")]
        if not len(j):
            continue
        U = unit(cov["RA"][:, k], cov["DE"][:, k])
        tr = cKDTree(U)
        dd, ii = tr.query(unit(ora[j], ode[j]))
        sp, _ = tr.query(U[ii], k=2)
        lim = np.maximum(radius, 2 * np.degrees(sp[:, 1]) * 3600 + 2)
        band = str(ex["filt"][e])
        mcol = keep[catalog.MAG_COLUMNS.get(band, "rmag")]
        for jj, d1, i1, l1 in zip(j, np.degrees(dd) * 3600, ii, lim):
            m = float(mcol[jj])
            if d1 > l1 or not abs(m - mag_in(mags, band)) < 1.0:
                continue
            cands.append(dict(id=str(keep["id"][jj]), k=int(k), exposure=str(ex["name"][e]),
                              mid=float(om[jj] + ex["exptime"][e] / 2 / 86400),    # the row's own time, not the exposure's
                              ra=float(ora[jj]), dec=float(ode[jj]), mag=m, band=band, dist=float(d1), sample=int(i1),
                              p=float(p[k])))
    log(f"single-night objects in the searched tiles: {len(om)}, inside the cloud: {len(cands)}")
    byk = {}
    for c in cands:
        byk.setdefault(c["k"], []).append(c)
    res = []
    for c in cands:
        grp, fit = _grow(arc, samples, c, byk, cov, site, link_radius, rms_max)
        if fit is None:
            continue
        res.append(dict(c, n=len(grp), rms=fit.rms, elements=fit.elements(), bound=fit.bound,
                        points=[dict(id=g["id"], exposure=g["exposure"], mid=g["mid"], ra=g["ra"], dec=g["dec"], mag=g["mag"],
                                     band=g["band"]) for g in grp]))
    res.sort(key=lambda r: (-r["n"], r["rms"]))
    per_season, searched = {}, set(sel.tolist())
    for k in range(len(cov["ix"])):
        y = int(np.floor((cov["mid"][k] - 51544.5) / 365.25 + 2000))
        s = per_season.setdefault(y, dict(exposures=0, searched=0, expected=0.0, ext=[]))
        s["exposures"] += 1
        if k in searched:
            s["searched"] += 1
            s["expected"] += float(p[k])
            s["ext"].append(extent(cov["RA"][:, k], cov["DE"][:, k])[0])
    for s in per_season.values():
        s["ext95_major_arcsec"] = round(float(np.median(s.pop("ext"))), 1) if s["ext"] else None
        s["expected"] = round(s["expected"], 2)
    return dict(n_exposures=len(sel), expected=float(p[sel].sum()), tiles=len(todo), tiles_searched=min(len(todo), max_tiles),
                per_year=per_season, candidates=res)


def _grow(arc, samples, c, byk, cov, site, link_radius, rms_max):
    """Refit the arc + candidate; then add the nearest predicted companion on another exposure while
    the fit stays bound with rms < rms_max."""
    a1 = arc.extend([c["mid"]], [c["ra"]], [c["dec"]], site=site)
    p, _ = a1.fit6(a1.to_p6(samples[c["sample"], :3], samples[c["sample"], 3:]))
    x0, v0 = a1.from_p6(p)
    o = orbit._orbit(a1, p)
    if o.rms > rms_max or not o.bound:
        return [c], None
    grp = [c]
    while True:
        ks = [k for k in byk if k not in {g["k"] for g in grp}]
        if not ks:
            break
        RA, DE = orbit.predict(np.r_[x0, v0], arc.t0, cov["mid"][ks], site)
        add = []
        for n, k in enumerate(ks):
            dd = [np.hypot(((u["ra"] - RA[0, n] + 180) % 360 - 180) * np.cos(np.radians(u["dec"])), u["dec"] - DE[0, n]) * 3600 for u in byk[k]]
            if min(dd) < link_radius:
                add.append((min(dd), byk[k][int(np.argmin(dd))]))
        for _, u in sorted(add, key=lambda x: x[0]):
            g = grp + [u]
            a2 = arc.extend([x["mid"] for x in g], [x["ra"] for x in g], [x["dec"] for x in g], site=site)
            p2, _ = a2.fit6(p)
            o2 = orbit._orbit(a2, p2)
            if o2.rms < rms_max and o2.bound:
                grp, p, o = g, p2, o2
                x0, v0 = a2.from_p6(p2)
                break
        else:
            break
    return grp, o
