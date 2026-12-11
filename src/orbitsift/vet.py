"""Vetoes that separate real movers from chance links of single-night catalogue objects.

Measured on NSC DR2 tiles: known TNOs pass, nearly all unmatched links fail. In order:

  miss    nights inside the link's span (+-5 d) whose exposures reach V + 0.3 and where the link's
          orbit predicts the position to < 5" (1 sigma): a real mover must have a single-night object
          within 3 sigma + 2" on >= min_found_frac of them (or on all but one).
  cr      detection FWHM < r x the exposure FWHM: cosmic ray or hot pixel. r depends on the depth
          margin (exposure depth95 - detection magnitude in its band): the 1st percentile of the
          FWHM ratio of known-TNO detections at that margin, capped at cr_fwhm_ratio (CR_MARGINS).
  trail   >= trail_min other single-night objects of the same exposure within 5' lie on one line
          through the detection (perpendicular distance < 1.5"): satellite trail.
  intra   detections whose night has another deep exposure covering them must be confirmed there
          (the NSC object has ndet >= 2, or another single-night object sits at the predicted
          position). Veto if none is confirmed and (>= 2 such nights, or one and rms >= 0.15").
  static  another NSC object within static_radius arcsec, whose epochs may lie more than static_min_dt days (10) from the
          detection (TAP query per detection): a star or galaxy that the Gaia / Legacy Survey veto missed.
          Veto if >= 2. A slow object's own detections a few nights away do not count.
  kepler  no bound barycentric two-body orbit fits the detections within kepler_rms_max arcsec rms.

A link is vetoed by miss, intra, static, kepler, or if fewer than 4 nights remain after dropping trail
detections and, when at least cr_min_flagged detections are cr (and not trail), the cr ones too.
"""
import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import catalog, known, orbit, tiles
from .link import AS, fit, from_plane, jacobian, predict, to_plane
from .orbit import centre_ra, unit


def mid_times(det, ex):
    """Mid-exposure UTC MJD and filter of each detection [[ra, dec, mjd, V], ...]: the NSC exposure
    starting within 45 s of the object's mjd (else the object mjd, a mean of start times, plus half the nearest
    exposure's time on that night, and '?')."""
    o = np.argsort(ex["mjd"])
    ms = ex["mjd"][o]
    out = []
    for _, _, mjd, _ in det:
        i = int(np.clip(np.searchsorted(ms, mjd), 1, len(ms) - 1)) if len(ms) > 1 else 0
        if len(ms) > 1 and abs(ms[i - 1] - mjd) < abs(ms[i] - mjd):
            i -= 1
        if len(ms) and abs(ms[i] - mjd) < 5e-4:
            j = o[i]
            out.append((mjd + ex["exptime"][j] / 2 / 86400, str(ex["filt"][j]), str(ex["name"][j])))
        elif len(ms) and abs(ms[i] - mjd) < 0.5:
            out.append((mjd + ex["exptime"][o[i]] / 2 / 86400, "?", None))
        else:
            out.append((mjd, "?", None))
    return out


def miss_test(link, orph, ex, vlim, ndet, site="W84", dist_range=(30.0, 150.0)):
    """Missing-night and intra-night confirmation counts for one link (see module docstring)."""
    det = np.array(link["det"])
    ra0, dec0, tm = centre_ra(det[:, 0]), det[:, 1].mean(), det[:, 2].mean()
    th, E = to_plane(det[:, 0], det[:, 1], det[:, 2], ra0, dec0, site)
    gsig = (1 / dist_range[0] - 1 / dist_range[1]) / 2
    p, rms, H = fit(th, det[:, 2] - tm, E, 1 / link["dist_au"], gsig, 0.2)
    H = H * (0.2 * AS) ** 2
    t0, t1 = det[:, 2].min() - 5, det[:, 2].max() + 5
    close = unit(ex["ra"], ex["dec"]) @ unit(ra0, dec0) > np.cos(np.radians(1.5))
    deep = np.flatnonzero(close & (ex["mjd"] > t0) & (ex["mjd"] < t1) & (vlim > link["V"] + 0.3))
    ora, odec, omjd = orph
    ok_n = {}
    for e in deep:                                    # prediction on each deep exposure, if good to < 5"
        m = ex["mjd"][e]
        _, En = to_plane(np.array([ra0]), np.array([dec0]), np.array([m]), ra0, dec0, site)
        J = jacobian(p, np.array([m - tm]), En)
        s1 = np.sqrt(max(np.linalg.eigvalsh(J @ H @ J.T).max(), 0)) / AS
        pra, pdec = from_plane(predict(p, np.array([m - tm]), En), ra0, dec0)
        if s1 > 5 or unit(pra, pdec)[0] @ unit(ex["ra"][e], ex["dec"][e]) < np.cos(np.radians(0.95)):
            continue
        n = int(np.floor(m - 0.5))
        k = np.flatnonzero((np.abs(omjd - m) < 0.4) & (np.abs((ora - pra[0] + 180) % 360 - 180) * np.cos(np.radians(pdec[0])) < 0.02)
                           & (np.abs(odec - pdec[0]) < 0.02))
        hit = False
        if len(k):                                    # prediction at each candidate's own mjd
            _, Ek = to_plane(ora[k], odec[k], omjd[k], ra0, dec0, site)
            qa, qd = from_plane(predict(p, omjd[k] - tm, Ek), ra0, dec0)
            hit = bool((np.hypot(((ora[k] - qa + 180) % 360 - 180) * np.cos(np.radians(qd)), odec[k] - qd) * 3600 < 3 * s1 + 2).any())
        ok_n[n] = ok_n.get(n, False) or hit
    intra_n = intra_c = 0
    for (ra, dec, mjd, _), oid in zip(det, link["ids"]):
        dm = np.abs(ex["mjd"][deep] - mjd)
        oth = deep[(dm < 0.4) & (dm > 2e-4) & (unit(ex["ra"][deep], ex["dec"][deep]) @ unit(ra, dec) > np.cos(np.radians(0.95)))]
        if ndet.get(oid, 1) >= 2:
            intra_n += 1
            intra_c += 1
            continue
        if not len(oth):
            continue
        intra_n += 1
        k = np.flatnonzero((np.abs(omjd - mjd) < 0.4) & (np.abs(omjd - mjd) > 2e-4) & (np.abs(odec - dec) < 0.01)
                           & (np.abs((ora - ra + 180) % 360 - 180) * np.cos(np.radians(dec)) < 0.01))
        if len(k):
            _, Ek = to_plane(ora[k], odec[k], omjd[k], ra0, dec0, site)
            qa, qd = from_plane(predict(p, omjd[k] - tm, Ek), ra0, dec0)
            intra_c += bool((np.hypot(((ora[k] - qa + 180) % 360 - 180) * np.cos(np.radians(qd)), odec[k] - qd) * 3600 < 2.0).any())
    found = sum(ok_n.values())
    return dict(rms_refit=rms, exp_nights=len(ok_n), found_nights=found, frac=found / len(ok_n) if ok_n else None,
                intra_nights=intra_n, intra_conf=intra_c)


def trail_test(d, orph, trail_min=5):
    """True if >= trail_min single-night objects of the same exposure line up with the detection."""
    ora, odec, omjd = orph
    ra, dec, mjd = d[:3]
    k = np.flatnonzero(np.abs(omjd - mjd) < 2e-4)
    x = ((ora[k] - ra + 180) % 360 - 180) * np.cos(np.radians(dec)) * 3600
    y = (odec[k] - dec) * 3600
    r = np.hypot(x, y)
    x, y = x[(r > 1) & (r < 300)], y[(r > 1) & (r < 300)]
    for phi in np.radians(np.arange(0, 180, 1.0)):
        if (np.abs(-np.sin(phi) * x + np.cos(phi) * y) < 1.5).sum() >= trail_min:
            return True
    return False


# (margin lo, margin hi, FWHM ratio): 1st percentile of the FWHM / exposure-FWHM ratio of 11,877 NSC DR2
# detections of known TNOs per depth-margin bin, capped at 0.8 (0.5 where a bin had < 50 detections; none had).
# With these and cr_min_flagged=2 the veto drops 32 of 1331 known-object links instead of 146 (flat 0.8, 1).
CR_MARGINS = ((-9.0, 0.0, 0.468), (0.0, 0.5, 0.651), (0.5, 9.0, 0.8))


def cr_test(d, fwhm_obj, ex, cr_fwhm_ratio=0.8, row=None, margins=CR_MARGINS):
    """True if the detection is much sharper than the exposure's seeing. With ``margins`` the ratio
    depends on the depth margin of the detection (``row``: its catalogue row, for the magnitude in the
    exposure's band); an unknown margin takes the lowest ratio. ``margins=()``: flat cr_fwhm_ratio."""
    ra, dec, mjd = d[:3]
    j = np.flatnonzero(np.abs(ex["mjd"] - mjd) < 2e-5)
    if not len(j):
        j = np.flatnonzero((np.abs(ex["mjd"] - mjd) < 0.4) & (unit(ex["ra"], ex["dec"]) @ unit(ra, dec) > np.cos(np.radians(1.1))))
    e = np.nanmedian(ex["fwhm"][j]) if len(j) else np.nan
    r = cr_fwhm_ratio
    if margins:
        k = j[0] if len(j) else None
        m = row.get(catalog.MAG_COLUMNS.get(str(ex["filt"][k]), ""), "") if row is not None and k is not None else ""
        dm = float(ex["depth"][k]) - float(m) if m and float(m) < 50 else np.nan
        r = min(cr_fwhm_ratio, next((t for lo, hi, t in margins if lo <= dm < hi), min(t for *_, t in margins)))
    return bool(fwhm_obj < r * e)


def static_test(link, static_radius=1.0, static_min_dt=10.0):
    """Per detection: another NSC object within static_radius " that may have an epoch more than static_min_dt days
    from the detection (|mean MJD - t| + half its MJD span above it: NSC gives the mean and the span only, so this is
    the farthest its epochs can be)? None if the TAP service fails. An object surely seen only within static_min_dt
    days can be the mover itself on nearby nights (a slow TNO near its stationary point) and is not counted."""
    out = []
    try:
        for (ra, dec, mjd, _), oid in zip(link["det"], link["ids"]):
            c = np.cos(np.radians(dec))
            objs = catalog.objects_near(ra, dec, static_radius)
            out.append(any(o["id"] != oid and np.hypot((float(o["ra"]) - ra) * c, float(o["dec"]) - dec) * 3600 < static_radius
                           and abs(float(o["mjd"]) - mjd) + float(o["deltamjd"]) / 2 > static_min_dt for o in objs))
    except Exception:
        return None
    return out


NEAR_KEP_RMS, NEAR_R_MIN = 0.3, 8.0       # near mode: exact two-body fit within 0.3" at >= 8 AU (main belt, Hildas out)


def near_rms_max(V):
    """Two-body rms allowed for a near-mode survivor of median magnitude V: NSC single-epoch astrometry is
    ~0.03-0.05" at V < 21 and ~0.1-0.15" at V 23."""
    return 0.2 if V <= 22.5 else 0.25


def near_rules(links, site="W84"):
    """Near-mode survivors among links that passed the local vetoes: >= 5 nights; two-body rms <= near_rms_max(V) or
    heliocentric e > 1.1; a physical orbit (e <= 1.1, or a bound fit within near_rms_max(V): one-season arcs leave e
    free and real TNOs drift hyperbolic); and not in a cluster: a link sharing >= 4 nights with >= 2 other such
    links within 3 deg is dropped with them unless its orbit is TNO-like (chance links in dense fields come in
    bunches on one set of nights). Sets l["vet"]["near"] = list of failed rules (empty: survives)."""
    S = []
    for l in links:
        v, k = l["vet"], l["vet"].get("kep") or {}
        why = [] if l["nights"] >= 5 else ["nights"]
        if not k.get("rms", np.inf) <= near_rms_max(l["V"]) and not k.get("e", 9) > 1.1:
            why.append("rms")
        if k.get("e", 9) > 1.1:
            t = v["times"]
            arc = orbit.Arc([x[0] for x in t], [d[0] for d in l["det"]], [d[1] for d in l["det"]], 0.2, l.get("sites", site))
            if not orbit.kepler_test(arc, near_rms_max(l["V"]), r_guess=l["dist_au"])["passed"]:
                why.append("unbound")
        v["near"] = why
        if not why:
            S.append(l)
    U = np.array([unit(l["ra"], l["dec"]) for l in S]).reshape(-1, 3)
    N = [{int(np.floor(d[2] - 0.5)) for d in l["det"]} for l in S]
    for q, l in enumerate(S):
        mates = sum(1 for j in np.flatnonzero(U @ U[q] > np.cos(np.radians(3))) if j != q and len(N[j] & N[q]) >= 4)
        k = l["vet"]["kep"]
        tno_like = k["rms"] <= 0.1 and k["e"] < 0.35 and k["i"] < 35 and 25 < k["a"] < 80
        if mates >= 2 and not tno_like:
            l["vet"]["near"] = ["cluster"]


def apply_vetters(doc, vetters):
    """Run plugin vetters ({name: object with check(link, ctx)}, see ``plugins.Vetter``) on every link of a
    vetted document. They can only add: each result goes to ``vet.plugins[name]``; a result with a true
    ``veto`` lists the plugin in ``vet.veto_plugins`` and clears ``survives``. A vetter gets a copy of the
    link, so it cannot change the core results; one that raises is recorded as ``{"error": ...}``."""
    ctx = copy.deepcopy({k: v for k, v in doc.items() if k != "links"})
    for l in doc["links"]:
        res = {}
        for name, p in vetters.items():
            try:
                r = p.check(copy.deepcopy(l), ctx)
                res[name] = dict(r) if r else {}
            except Exception as e:
                res[name] = dict(error=f"{type(e).__name__}: {e}")
        l["vet"]["plugins"] = res
        bad = [n for n, r in res.items() if r.get("veto")]
        if bad:
            l["vet"]["veto_plugins"] = bad
            l["vet"]["survives"] = False
    return doc


def vet(doc, site="W84", static=True, kepler=True, ident=False, min_found_frac=0.7, cr_fwhm_ratio=0.8,
        cr_margins=CR_MARGINS, cr_min_flagged=2, trail_min=5, static_radius=1.0, static_min_dt=10.0, kepler_rms_max=0.2, workers=2, ident_backend="jpl", vetters=None, ident_two_pass=True):
    """Apply all vetoes to the links of a ``link`` output document (in place) and return it.

    Each link gets a ``vet`` dict with the test results, the veto flags and ``survives``; with
    ident=True survivors are also matched against known objects (``known``: list of nearby objects; JPL
    sb_ident, or SkyBoT with ident_backend='skybot'). ``vetters``: plugin checks run after the core
    ones (``apply_vetters``)."""
    box = doc["box"]
    dr = (doc["params"]["dist_min"], doc["params"]["dist_max"])
    nb, near = doc.get("blocks", 1), doc["params"].get("near")
    if near:                                     # near mode: the same rows as the linker (core + margin)
        rows = catalog.block_orphans(tiles.tile((box[0] + box[1]) / 2, (box[2] + box[3]) / 2), tiles.tiles_in(*doc["data_box"]))
        ex = catalog.exposures(box, margin=1.6 + doc["params"]["margin"])
        kepler = False                           # near_rules replace the bound two-body test
    elif nb > 1:                                   # cross-tile link: the same merged rows, exposures around the whole block
        rows = catalog.block_orphans(doc["tile"], tiles.block(doc["tile"], nb))
        ex = catalog.exposures(box, margin=1.6 + nb // 2)
    else:
        rows = catalog.orphans(box)
        ex = catalog.exposures(box)
    vl = catalog.vlimit(ex)
    orph = tuple(np.array([float(r[k]) for r in rows]) for k in ("ra", "dec", "mjd"))
    fwo = {r["id"]: float(r["fwhm"]) for r in rows}
    byid = {r["id"]: r for r in rows}
    ndet = {r["id"]: int(float(r["ndet"])) for r in rows}
    for l in doc["links"]:
        v = l["vet"] = dict(miss=miss_test(l, orph, ex, vl, ndet, site, dr))
        v["trail"] = [trail_test(d, orph, trail_min) for d in l["det"]]
        v["cr"] = [cr_test(d, fwo.get(i, np.nan), ex, cr_fwhm_ratio, byid.get(i), cr_margins) for d, i in zip(l["det"], l["ids"])]
        mi = v["miss"]
        v["veto_miss"] = bool(mi["frac"] is not None and mi["frac"] < min_found_frac and mi["found_nights"] < mi["exp_nights"] - 1)
        ncr = sum(c and not t for c, t in zip(v["cr"], v["trail"]))
        bad = [c or t for c, t in zip(v["cr"], v["trail"])] if ncr >= cr_min_flagged else v["trail"]
        v["veto_crtrail"] = len({int(np.floor(d[2] - 0.5)) for d, b in zip(l["det"], bad) if not b}) < 4
        # one unconfirmed night is tolerated for a tight fit
        v["veto_intra"] = bool(mi["intra_conf"] == 0 and (mi["intra_nights"] >= 2 or (mi["intra_nights"] == 1 and l["rms"] >= 0.15)))
        v["times"] = mid_times(l["det"], ex)
        if near:
            arc = orbit.Arc([x[0] for x in v["times"]], [d[0] for d in l["det"]], [d[1] for d in l["det"]], 0.2, l.get("sites", site))
            try:
                o = orbit.free_fit(arc, l["dist_au"])
                el = orbit.helio_elements(o.x0, o.v0, o.t0)
                v["kep"] = dict(rms=o.rms, r=o.r, a=el["a"], e=el["e"], i=el["i"])
            except Exception as e:                 # no fit: vetoed below
                v["kep"] = dict(error=f"{type(e).__name__}: {e}")
            v["veto_kep"] = not (v["kep"].get("rms", np.inf) <= NEAR_KEP_RMS and v["kep"].get("r", 0) >= NEAR_R_MIN)
        v["pass_local"] = not (v["veto_miss"] or v["veto_crtrail"] or v["veto_intra"] or v.get("veto_kep"))
    if near:
        near_rules([l for l in doc["links"] if l["vet"]["pass_local"]], site)
        for l in doc["links"]:
            l["vet"]["veto_near"] = bool(l["vet"].get("near"))
            l["vet"]["pass_local"] &= not l["vet"]["veto_near"]
    todo = [l for l in doc["links"] if l["vet"]["pass_local"]]
    if static:
        with ThreadPoolExecutor(workers) as P:
            for l, st in zip(todo, P.map(lambda l: static_test(l, static_radius, static_min_dt), todo)):
                l["vet"]["static"] = st
                l["vet"]["veto_static"] = None if st is None else sum(st) >= 2
        todo = [l for l in todo if l["vet"]["veto_static"] is False]
    mode = doc["params"].get("mode")
    far = mode in ("far", "multiyear")                 # far / multi-year: a bound fit within 0.3"; far also >= 5 nights
    for l in todo:
        if mode == "far" and l["nights"] < 5:
            l["vet"]["veto_nights"] = True
            l["vet"]["survives"] = False
            continue
        if kepler:
            t = l["vet"]["times"]
            arc = orbit.Arc([x[0] for x in t], [d[0] for d in l["det"]], [d[1] for d in l["det"]], 0.15, l.get("sites", site))
            k = l["vet"]["kepler"] = orbit.kepler_test(arc, 0.3 if far else kepler_rms_max, r_guess=l["dist_au"])
            l["vet"]["veto_kepler"] = not k["passed"]
        l["vet"]["survives"] = not l["vet"].get("veto_kepler", False)
    for l in doc["links"]:
        l["vet"].setdefault("survives", False)
    if vetters:
        apply_vetters(doc, vetters)
    for l in doc["links"]:
        if ident and l["vet"]["survives"]:
            k = len(l["det"]) // 2
            l["vet"]["known"] = known.identify(l["det"][k][0], l["det"][k][1], l["det"][k][2], site, half_width=0.5, max_dist=1800,
                                                backend=ident_backend, two_pass=ident_two_pass, allow=True)
    doc["vetted"] = dict(static=static, kepler=kepler, ident=ident, survivors=sum(l["vet"]["survives"] for l in doc["links"]))
    return doc
