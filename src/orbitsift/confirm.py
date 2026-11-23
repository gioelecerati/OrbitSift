"""Confirm a candidate on archival images it was never found on (``orbitsift confirm``).

For a track (its rows: ra, dec, UTC mid-exposure MJD, V): an orbit and 400 clones from the rows alone; the exposures
of the local tables (``expindex``) that hold it, decided here; forced PSF photometry and a shift-and-stack on the
exposures the rows never used, with 8 local and 24 null tracks and shifted twins; the rows checked on their own
images; a joint refit, leave-one-opposition-out, the known-object and registry checks; a tiered verdict with frozen
thresholds (``presets/confirm_v2.json``; ``confirm_v1`` = the same without the per-row tests). Only exposure and
file ids leave the machine (``net`` strict mode).

The rule is the survey's (PREREG_FORCED / FORCED2 / STAGE2 / OTHERARCH, INDEP_REG); the scratch code it ports is
named in each function.
"""
import hashlib
import json
import math
import random

import numpy as np
from scipy import ndimage, optimize

from . import expindex, extend, growth, images, net, orbit

PRESET = "confirm_v2"


def load_rule(over=None, name=PRESET):
    """The frozen rule of the preset with single keys overridden -> (rule, preset dict, modified)."""
    p = growth.preset(name)
    r = dict(p["rule"])
    bad = set(over or {}) - set(r)
    if bad:
        raise ValueError(f"unknown [confirm.rule] key(s): {', '.join(sorted(bad))}")
    r.update(over or {})
    return r, p, growth.rule_sha(r) != p["rule_sha256"]


RULE = growth.preset(PRESET)["rule"]


# ---------------------------------------------------------------- orbit, clones, the exposure plan
def start(det, rule=RULE, site="W84", T=None):
    """Orbit and clones from the rows alone (sel.plan_one): det = [[ra, dec, mjd, V or None], ...]. With an exposure
    table T, each row is matched to its exposure: 'mid' (within 1 s of the mid time), 'start' (within 1 s of the start:
    moved to mid, as NSC DR2 rows give the start), else 'unmatched' (kept as given). -> dict."""
    d = np.array(sorted([[r[0], r[1], r[2], np.nan if r[3] is None else r[3]] for r in det], key=lambda r: r[2]), float)
    ra, de, t, V = d[:, 0], d[:, 1], d[:, 2].copy(), d[:, 3]
    tc = []
    if T is not None and len(T["exposure"]):
        mid, half = T["mjd_mid"], T["exptime"] / 172800
        o = np.argsort(mid)
        for i, ti in enumerate(t):
            j = o[np.clip(np.searchsorted(mid[o], [ti - half.max() - 1e-4, ti + 1e-4]), 0, len(o))[0]:
                  np.clip(np.searchsorted(mid[o], ti + half.max() + 1e-4), 0, len(o))]
            dm, ds = np.abs(mid[j] - ti) * 86400, np.abs(mid[j] - half[j] - ti) * 86400
            if len(j) and dm.min() <= 1:
                tc.append(dict(row=i, time_src="mid", exposure=str(T["exposure"][j[dm.argmin()]])))
            elif len(j) and ds.min() <= 1:
                k = j[ds.argmin()]
                t[i] = mid[k]
                tc.append(dict(row=i, time_src="start", moved_s=round(float(half[k] * 86400), 3), exposure=str(T["exposure"][k])))
            else:
                tc.append(dict(row=i, time_src="unmatched"))
    arc = orbit.Arc(t, ra, de, rule["sigma"], site)
    f = orbit.fit(arc, rule["r_min"], rule["r_max"])
    if f is None:
        return dict(arc=arc, orbit=None, used_mjd=t, time_check=tc)
    S = orbit.sample(arc, f, rule["clones"], seed=rule["clone_seed"])
    jd, obs = orbit.observer(t, site)
    p = orbit.kepler(S[:1, :3], S[:1, 3:], jd - f.t0)[0]
    g = 5 * np.log10(np.linalg.norm(p, axis=1) * np.linalg.norm(p - obs, axis=1))
    ok = np.isfinite(V)
    H, flag = (float(np.mean(V[ok] - g[ok])), None) if ok.any() else (float(rule["V_default"] - np.mean(g)), "no magnitudes: V 23.5")
    return dict(arc=arc, orbit=f, S=S, t0=float(f.t0), state=[float(v) for v in S[0]], H=H, H_flag=flag, used_mjd=t,
                fit_rms=float(f.rms), time_check=tc)


def plan(st, T, rule=RULE, have=(), sites=None):
    """The exposure plan, fixed before any fetch (sel.plan_one + sel2.pick): unused exposures with predicted S/N >=
    snr_pred_min and clone extent <= ext95_max (mode P); per night its per_night best; then at most max_exposures,
    exposures of ``have`` (already measured for this orbit) first, then nights round-robin over the oppositions (gap >
    season_gap d; best predicted night S/N first inside one, oppositions in order of their best night). Exposures with
    q99 up to s_q99_max go to search mode (S); larger clouds are listed for ``extend``. Own exposures (a row's) go to
    the row check. -> dict."""
    E = expindex.covered(T, st["S"], st["t0"], st["H"], st["used_mjd"], rule, sites)
    own = [x for x in E if x["arm"] == "own"]
    U = [x for x in E if x["arm"] == "unused" and x["snr_raw"] >= rule["snr_pred_min"]]
    P = [dict(x, mode="P") for x in U if x["ext_raw"] <= rule["ext95_max"]]
    Sx = [dict(x, mode="S") for x in U if x["ext_raw"] > rule["ext95_max"] and x["q99"] <= rule["s_q99_max"]]
    listed = [x for x in U if x["ext_raw"] > rule["ext95_max"] and x["q99"] > rule["s_q99_max"]]
    by = {}
    for x in sorted(P, key=lambda x: -x["snr_pred"]):
        by.setdefault(x["night"], []).append(x)
    by = {n: v[:rule["per_night"]] for n, v in by.items()}
    take = _pick(by, set(have), rule)
    return dict(exposures=take, search=Sx, own=own, listed=listed, n_eligible_exp=sum(len(v) for v in by.values()),
                n_eligible_nights=len(by), testable=len({x["night"] for x in take}) >= rule["testable_nights"])


def _pick(by, have, rule):
    """sel2.pick: exposures already measured first, then nights round-robin over the oppositions."""
    E = [x for n in by for x in by[n]]
    take = [x for x in sorted(E, key=lambda x: x["mid"]) if x["exposure"] in have]
    got = {x["night"] for x in take}
    ns = sorted(by, key=lambda n: -math.hypot(*[x["snr_pred"] for x in by[n]]))
    seas = []
    for n in sorted(by):
        if seas and n - seas[-1][-1] <= rule["season_gap"]:
            seas[-1].append(n)
        else:
            seas.append([n])
    q = [[n for n in ns if n in s and n not in got] for s in seas]
    q.sort(key=lambda l: ns.index(l[0]) if l else 10 ** 9)
    while len(take) < rule["max_exposures"] and any(q):
        for l in q:
            if l and len(take) + len(by[l[0]]) <= rule["max_exposures"]:
                take += by[l.pop(0)]
            elif l:
                l.pop(0)
    return sorted(take, key=lambda x: x["mid"])


# ---------------------------------------------------------------- measurement
def tracks(ra, dec, pa, rule=RULE):
    """Track positions (forced.offsets): 0 the prediction, 1-8 the local offsets along / across the motion, then the
    first ``controls`` of extend.CONTROLS (60-120")."""
    c = math.cos(math.radians(dec))
    p = math.radians(pa)
    al, ac = (math.sin(p), math.cos(p)), (math.cos(p), -math.sin(p))          # unit (E, N)
    P = [(0.0, 0.0)] + [(a * al[0] + b * ac[0], a * al[1] + b * ac[1]) for a, b in rule["local_offsets"]] + \
        [tuple(v) for v in extend.CONTROLS[:rule["controls"]]]
    return [(ra + e / 3600 / c, dec + n / 3600) for e, n in P]


def shifted(ra, dec, shift):
    """A sky offset (east, north ["]) applied to a position (forced2.pred)."""
    d = dec + shift[1] / 3600
    return ra + shift[0] / 3600 / math.cos(math.radians(d)), d


def _flux(fr, ra, dec, h):
    """Forced PSF flux and error in units of a G = 23 source, and the stamp (forced.flux)."""
    x, y = fr.sky2pix(ra, dec)
    if not (np.isfinite(x[0]) and np.isfinite(y[0])):
        return None, None
    im, o, sg = extend._stamp(fr, x[0], y[0], h, 12, 3 * fr.psf_s)
    if im is None:
        return None, None
    f, e = images.psf_flux(im, x[0] - o[0], y[0] - o[1], fr.psf_s, sg)
    u = 10 ** (0.4 * (fr.zp - 23.0))
    return (f / u, e / u), (im / u, float(x[0] - o[0]), float(y[0] - o[1]))


def predict(st, mjd, site):
    R, D = orbit.predict(np.array([st["state"]]), st["t0"], np.array([mjd]), site)
    return float(R[0, 0]), float(D[0, 0])


def measure_frame(fr, x, st, rule=RULE, shifts=((0.0, 0.0),)):
    """One calibrated frame, at its own header mid time, for the target and every shift (twins) -> list of
    (record, stamp or None). Record = the survey's forced.py record: f [[flux, err] or None] per track, fit, ..."""
    out = []
    ra0, de0 = predict(st, fr.mid, fr.site)
    for sh in shifts:
        ra, de = shifted(ra0, de0, sh)
        f0, s0 = _flux(fr, ra, de, rule["stamp"] // 2)
        if f0 is None:
            out.append((dict(status="off_ccd"), None))
            continue
        F = [f0] + [_flux(fr, a, d, rule["stamp"] // 2)[0] for a, d in tracks(ra, de, x["pa"], rule)[1:]]
        try:
            m = extend.point(fr, ra, de, rule["fit_radius"])
        except (ValueError, IndexError, np.linalg.LinAlgError):
            m = None
        r = dict(status="measured", ccd=fr.path.split("/")[-1], frame_mid=fr.mid, time_src=getattr(fr, "time_src", ""),
                 dt_s=round((fr.mid - x["mid"]) * 86400, 2), filt=fr.filt, exptime=fr.exptime, pixscale=fr.ps,
                 fwhm=round(2.355 * fr.psf_s * fr.ps, 3), zp=round(fr.zp, 3), nstar=fr.nstar, wcs_rms=round(fr.wcs_rms, 3),
                 ra=ra, dec=de, f=[None if v is None else [float(v[0]), float(v[1])] for v in F], fit=m,
                 stamp_xy=[s0[1], s0[2]])
        out.append((r, s0[0].astype(np.float32)))
    return out


# ---------------------------------------------------------------- features and the stack rule (feat.py)
def _comb(fe):
    fe = [v for v in fe if v is not None and v[1] > 0 and np.isfinite(v[0])]
    if not fe:
        return None
    w = np.array([1 / v[1] ** 2 for v in fe])
    f = np.array([v[0] for v in fe])
    return float((w * f).sum() / w.sum() * math.sqrt(w.sum()))


def _wmed(f, w):
    o = np.argsort(f)
    c = np.cumsum(w[o])
    return float(f[o][np.searchsorted(c, 0.5 * c[-1])])


def keep(M, j, rule=RULE):
    """Outlier clip of track j: drop exposures whose flux is off the inverse-variance weighted median by more than
    clip_err x err + clip_frac x |median| (a star or an artefact under the track on one exposure)."""
    V = [(r, r["f"][j]) for r in M if r["f"][j] is not None and r["f"][j][1] > 0 and np.isfinite(r["f"][j][0])]
    if len(V) < 2:
        return [r for r, _ in V]
    f = np.array([v[0] for _, v in V])
    e = np.array([v[1] for _, v in V])
    m = _wmed(f, 1 / e ** 2)
    return [r for (r, v) in V if abs(v[0] - m) <= rule["clip_err"] * v[1] + rule["clip_frac"] * abs(m)]


def flux_feats(M, j, rule=RULE):
    """S/N_tot, jackknife (min over nights of S/N_tot with that night left out), nights and per-night S/N of track j."""
    M = keep(M, j, rule)
    by = {}
    for r in M:
        by.setdefault(r["plan"]["night"], []).append(r["f"][j])
    tot = _comb([v for l in by.values() for v in l])
    jk = min([_comb([v for n2, l in by.items() if n2 != n for v in l]) or -99 for n in by]) if len(by) >= 2 else None
    sn = {n: _comb(l) for n, l in by.items()}
    return tot, jk, sum((s or -99) >= 3 for s in sn.values()), sn


def stack(M, Z, size=51):
    """Inverse-variance weighted mean of the stamps, each shifted so its prediction is at the centre; weighted PSF
    sigma [px]."""
    c = size // 2
    acc, wt, sg = np.zeros((size, size)), 0.0, []
    for r in M:
        e = r["plan"]["exp"]
        if e not in Z or not r["f"][0] or r["f"][0][1] <= 0:
            continue
        sx, sy = r["stamp_xy"]
        w = 1 / r["f"][0][1] ** 2
        acc += w * ndimage.shift(Z[e].astype(float), (c - sy, c - sx), order=1)
        wt += w
        sg.append((w, r["fwhm"] / 2.355 / r.get("pixscale", images.PIX)))
    if not wt:
        return None, None
    return acc / wt, sum(a * b for a, b in sg) / sum(a for a, _ in sg)


def centroid(im, s, hw, ps):
    """Gaussian (fixed sigma s px) + background fit in a (2 hw + 1)^2 box at the centre of the stack -> offset from the
    centre ["] and amplitude S/N (noise from the outer ring)."""
    c = im.shape[0] // 2
    a, b = c - hw, c + 1 + hw
    box = im[a:b, a:b]
    yy, xx = np.mgrid[a:b, a:b]
    ring = np.ones_like(im, bool)
    ring[c - 15:c + 16, c - 15:c + 16] = False
    noise = 1.4826 * np.median(np.abs(im[ring] - np.median(im[ring])))

    def res(p):
        return (p[0] * np.exp(-((xx - p[1]) ** 2 + (yy - p[2]) ** 2) / (2 * s * s)) + p[3] - box).ravel() / noise
    try:
        r = optimize.least_squares(res, [max(im[c - 2:c + 3, c - 2:c + 3].max(), 1e-3 * noise), float(c), float(c), float(np.median(box))],
                                   bounds=([-np.inf, a, a, -np.inf], [np.inf, b - 1, b - 1, np.inf]))
        J = r.jac
        snr = r.x[0] / math.sqrt(np.linalg.inv(J.T @ J)[0, 0])
    except (ValueError, np.linalg.LinAlgError):
        return None, None
    return float(math.hypot(r.x[1] - c, r.x[2] - c) * ps), float(snr)


def features(R, Z, rule=RULE):
    """Features of one target (feat.feats): R {exposure: record}, Z {exposure: stamp}."""
    M = [r for r in R.values() if r.get("status") == "measured" and r.get("f") and r["f"][0]]
    nights = sorted({r["plan"]["night"] for r in M})
    seas = []
    for t in sorted(r["plan"]["mid"] for r in M):
        if not seas or t - seas[-1] > rule["season_gap"]:
            seas.append(t)
        else:
            seas[-1] = t
    nt = 1 + len(rule["local_offsets"]) + rule["controls"]
    tr = [flux_feats(M, j, rule) for j in range(nt)] if M else [(None, None, 0, {})] * nt
    im, s = stack(keep(M, 0, rule), Z, rule["stamp"]) if M else (None, None)
    ps = float(np.median([r.get("pixscale", images.PIX) for r in M])) if M else images.PIX
    off, csnr = centroid(im, s, rule["centroid_box"], ps) if im is not None else (None, None)
    return dict(n_meas=len(M), nights=len(nights), seasons=len(seas), snr_tot=tr[0][0], jk=tr[0][1], n3=tr[0][2], off=off,
                csnr=csnr, night_snr={str(k): v for k, v in tr[0][3].items()}, null=[(t[0], t[1], t[2]) for t in tr[1:]])


def stack_rule(f, rule=RULE):
    """The frozen stack rule (feat.rule): >= testable_nights nights, S/N_tot >= snr_tot, jackknife >= jk, stacked
    centroid within ``centroid`` of the prediction, S/N_tot above every local track, at most null_max of the null
    tracks meeting the flux part -> dict(passed, failed [names], null_pass)."""
    T, J = rule["snr_tot"], rule["jk"]
    fp = lambda tot, jk: tot is not None and jk is not None and tot >= T and jk >= J
    nloc = len(rule["local_offsets"])
    npass = sum(fp(t[0], t[1]) for t in f["null"])
    failed = [k for k, bad in (
        ("nights", f["nights"] < rule["testable_nights"]),
        ("snr_tot", not (f["snr_tot"] is not None and f["snr_tot"] >= T)),
        ("jk", not (f["jk"] is not None and f["jk"] >= J)),
        ("centroid", f["off"] is None or f["off"] > rule["centroid"]),
        ("local", f["snr_tot"] is None or any(t[0] is not None and t[0] >= f["snr_tot"] for t in f["null"][:nloc])),
        ("nulls", npass > rule["null_max"])) if bad]
    return dict(passed=not failed, failed=failed, null_pass=npass, null_tracks=sum(t[0] is not None for t in f["null"]))


def null_pass(f, rule=RULE):
    """Null tracks meeting the flux part of the rule (no centroid test), and null tracks measured."""
    T, J = rule["snr_tot"], rule["jk"]
    return (sum(t[0] is not None and t[1] is not None and t[0] >= T and t[1] >= J for t in f["null"]),
            sum(t[0] is not None for t in f["null"]))


def positions(R, rule=RULE):
    """Per-exposure PSF rows of a passing stack (verdict2.positions): own exposure, fit S/N >= pos_snr, offset <=
    pos_offset, shape in the window, kept by the clip."""
    M = [r for r in R.values() if r.get("status") == "measured" and r.get("f") and r["f"][0]]
    K = {id(r) for r in keep(M, 0, rule)}
    lo, hi = rule["shape"]
    out = []
    for r in M:
        m = r.get("fit")
        if m and id(r) in K and m["snr"] >= rule["pos_snr"] and m["offset"] <= rule["pos_offset"] and lo <= m["shape"] <= hi \
                and not m.get("masked"):
            out.append(dict(exp=r["plan"]["exp"], ccd=r.get("ccd"), mjd_mid=r["frame_mid"], night=r["plan"]["night"],
                            band=r.get("filt"), ra=m["ra"], dec=m["dec"], snr=round(m["snr"], 2),
                            sig=round(max(m.get("sig", float("nan")), rule["sig_floor"]), 3), mag_G23=round(m["mag"], 2),
                            offset=round(m["offset"], 3), forced_snr=round(r["f"][0][0] / r["f"][0][1], 2),
                            time_src=r.get("time_src", ""), site=r.get("site", "W84")))
    return sorted(out, key=lambda z: z["mjd_mid"])


def twin_offsets(n, rule=RULE, seed=None):
    """n fixed sky offsets (east, north ["]) of 20-50" in random directions (sel2: random.Random(twin_seed))."""
    rs = random.Random(rule["twin_seed"] if seed is None else seed)
    out = []
    for _ in range(n):
        a, r = rs.uniform(0, 2 * math.pi), rs.uniform(*rule["twin_r"])
        out.append((r * math.sin(a), r * math.cos(a)))
    return out


def meas_key(x, st, rule, shifts):
    """Measurement cache key: exposure, orbit state, shifts and the measurement keys of the rule."""
    keys = {k: rule[k] for k in ("local_offsets", "controls", "fit_radius", "stamp")}
    s = json.dumps([x["exposure"], [round(v, 9) for v in st["state"]], round(st["t0"], 9), shifts, keys], sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:20]


# ---------------------------------------------------------------- fetch by exposure id, the measurement cache
CONNECTOR = {"DECam": "noirlab", "MegaCam": "cadc"}       # HSC: request files only (smoka.request); frames measured when local
TIME_SRC = {"DECam": "MJD-OBS+EXPTIME/2", "MegaCam": "SHUTOPEN/SHUTCLOS", "HSC": "MJD-STR/MJD-END"}


def _cache(*parts):
    from .config import cache_dir
    p = cache_dir().joinpath("confirm", *parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def frames(x, ra, dec, tmp, log=print):
    """Calibrated frames of exposure x (a plan entry) whose CCD holds one of the positions, fetched by exposure id only;
    the cuts go to the folder tmp -> (frames, status). Status: ok | no_ccd | fetch_fail | frame_fail | not_fetched (HSC,
    or not public)."""
    from pathlib import Path
    from . import archives
    a = CONNECTOR.get(x["inst"])
    if a is None or x.get("public", "1") not in ("1", "True", "true", ""):
        return [], "not_fetched"
    e = dict(archive=a, id=x["exposure"][:17] if x["inst"] == "DECam" else x["exposure"], mjd=x["mid"] - x["exptime"] / 172800,
             exptime=x["exptime"], inst=x["inst"], site=x["site"], filt=x["band"], by_id=True, **({"pad": x["pad"]} if "pad" in x else {}))
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    try:
        paths = archives.connectors([a])[a].fetch(e, lambda m, s: (ra, dec), Path(tmp))
    except extend.SKIP as ex:
        log(f"  {x['exposure']}: fetch failed ({type(ex).__name__}: {str(ex)[:120]})")
        return [], "fetch_fail"
    out, err = [], None
    for p in paths:
        try:
            fr = extend.Frame(str(p), float(ra[0]), float(dec[0]))
        except extend.SKIP as ex:
            err = repr(ex)[:150]
            continue
        fr.time_src = TIME_SRC[x["inst"]]
        out.append(fr)
    return out, "ok" if out else "frame_fail" if err else "no_ccd"


def measure(x, st, rule=RULE, shifts=((0.0, 0.0),), log=print):
    """Forced photometry on one planned exposure for the target and its twins, cached under <cache>/confirm/meas
    (exposure, orbit state, shifts, the measurement keys of the rule) -> [(record, stamp or None)] per shift."""
    import tempfile
    shifts = [tuple(float(v) for v in s) for s in shifts]
    k = meas_key(x, st, rule, shifts)
    pj, pz = _cache("meas", k + ".json"), _cache("meas", k + ".npz")
    if pj.exists():
        R = json.loads(pj.read_text())
        Z = dict(np.load(pz)) if pz.exists() else {}
        return [(r, Z.get(str(i))) for i, r in enumerate(R)]
    ra0, de0 = predict(st, x["mid"], x["site"])
    pts = [p for sh in shifts for p in tracks(*shifted(ra0, de0, sh), x["pa"], rule)[:9]]
    out = None
    with tempfile.TemporaryDirectory(dir=_cache("cut", "x").parent) as tmp:
        fs, status = frames(x, [p[0] for p in pts], [p[1] for p in pts], tmp, log)
        for fr in fs:
            got = measure_frame(fr, x, st, rule, shifts)
            if got[0][0]["status"] == "measured":
                out = got
                break
    out = out or [(dict(status=status if status != "ok" else "off_ccd"), None)] * len(shifts)
    plan = dict(x, exp=x["exposure"])
    out = [(dict(r, plan=plan, site=x["site"]), s) for r, s in out]
    if status != "fetch_fail":                                  # a failed fetch is retried on the next run
        net.save(pj, json.dumps([r for r, _ in out], default=float))
        Z = {str(i): s for i, (_, s) in enumerate(out) if s is not None}
        if Z:
            np.savez_compressed(pz, **Z)
    return out


# ---------------------------------------------------------------- the row image check (vrow_a3, vg.meas_one, fitv)
def ok_point(m, R, rule=RULE):
    """vg.ok_pt: a point source with S/N >= row_snr, shape in the window, within R ["] of the place."""
    lo, hi = rule["shape"]
    return m is not None and m["snr"] >= rule["row_snr"] and lo <= m["shape"] <= hi and not m.get("masked") and m["offset"] <= R


def _conc(r, x, y):
    """Concentration of a source in a background-subtracted image: flux within 2.5 px / flux within 7 px."""
    yi, xi = int(round(y)), int(round(x))
    s = r[yi - 8:yi + 9, xi - 8:xi + 9]
    if s.shape != (17, 17) or not np.isfinite(s).all():
        return None
    yy, xx = np.mgrid[yi - 8:yi + 9, xi - 8:xi + 9]
    d = np.hypot(xx - x, yy - y)
    tot = s[d < 7].sum()
    return float(s[d < 2.5].sum() / tot) if tot > 0 else None


def profile(r, bad, xy, stars):
    """The row's concentration against the CCD's calibration stars (c7opp2 prof.py): stars > 15 px from the row with
    clean 17 px stamps -> dict(n_stars, conc, star_conc, conc_minus_star)."""
    x, y = xy
    C = [c for sx, sy in stars if np.hypot(sx - x, sy - y) > 15 and 8 <= sx < r.shape[1] - 9 and 8 <= sy < r.shape[0] - 9
         and not bad[int(round(sy)) - 8:int(round(sy)) + 9, int(round(sx)) - 8:int(round(sx)) + 9].any()
         and (c := _conc(r, sx, sy)) is not None]
    c0 = _conc(r, x, y)
    sc = float(np.median(C)) if C else None
    return dict(n_stars=len(C), conc=c0, star_conc=sc, conc_minus_star=None if c0 is None or sc is None else round(c0 - sc, 3))


def sharp(m, prof, rule=RULE):
    """Row test 1 (rule2_vet CRITERIA T1): a row sharper than the PSF of the stars on the same CCD is an artefact
    (cosmic ray): free-width ratio < row_sharp_ratio and concentration above the stars' by > row_sharp_conc. Fewer
    than row_sharp_stars stars or no profile -> None (untested, kept). -> True (artefact) | False | None."""
    if not prof or prof.get("conc_minus_star") is None or prof["n_stars"] < rule["row_sharp_stars"]:
        return None
    return bool(m["shape"] < rule["row_sharp_ratio"] and prof["conc_minus_star"] > rule["row_sharp_conc"])


def night_motion(rows, rule=RULE):
    """Row test 2 (c7opp2 motion.py): on every night with >= 2 passing rows, the displacement of each row from the
    night's first one must be the one an orbit fitted to the OTHER nights' passing rows predicts (needs >= 2 other
    nights): chi = |measured - predicted| / hypot(sigma pair, clone spread) <= row_motion_chi. A night whose predicted
    displacement is below row_motion_min sigma is untestable. -> [dict(night, rows, chi, pred_sig, failed)]."""
    ok = [r for r in rows if r.get("ok")]
    nt = {id(r): expindex.night(r["mid"], r["site"]) for r in ok}
    out = []
    for n in sorted(set(nt.values())):
        rr = sorted([r for r in ok if nt[id(r)] == n], key=lambda r: r["mid"])
        oth = [r for r in ok if nt[id(r)] != n]
        if len(rr) < 2 or len({nt[id(r)] for r in oth}) < 2:
            continue
        arc = orbit.Arc([r["mid"] for r in oth], [r["ra"] for r in oth], [r["dec"] for r in oth],
                        np.full(len(oth), rule["sigma"]), [r["site"] for r in oth])
        if len(oth) < 3:                                     # 2 rows: fewer residuals than the 6 orbit unknowns
            continue
        try:
            o = orbit.fit(arc, rule["r_min"], rule["r_max"])
        except (ValueError, np.linalg.LinAlgError):
            o = None
        if o is None:
            continue
        R, D = orbit.predict(orbit.sample(arc, o, 200), o.t0, np.array([r["mid"] for r in rr]), rr[0]["site"])
        a, cd = rr[0], math.cos(math.radians(rr[0]["dec"]))
        for k, b in enumerate(rr[1:], 1):
            m = np.array([(b["ra"] - a["ra"]) * cd, b["dec"] - a["dec"]]) * 3600
            p = np.array([(R[:, k] - R[:, 0]) * cd, D[:, k] - D[:, 0]]) * 3600
            sg = math.hypot(max(a["sig"], 0.02), max(b["sig"], 0.02))
            pm = np.median(p, axis=1)
            chi = float(np.hypot(*(m - pm)) / math.hypot(sg, float(np.hypot(*p.std(axis=1)))))
            ps = float(np.hypot(*pm) / sg)
            out.append(dict(night=n, rows=[a["i"], b["i"]], chi=round(chi, 2), pred_sig=round(ps, 2),
                            testable=ps >= rule["row_motion_min"], failed=bool(ps >= rule["row_motion_min"] and chi > rule["row_motion_chi"])))
    return out


def brightness(rows, rule=RULE):
    """Row test 3 (rule2_vet bright.py): a passing row fails if its magnitude differs by more than row_mag_band from
    the median of the other passing rows in its band (>= 2 of them), or by more than row_mag_all from the median of
    all other passing rows after the colour terms row_mag_colour (band -> r). -> {row i: dict(d_band, d_all, failed)}."""
    ok = [r for r in rows if r.get("ok") and r.get("mag") is not None]
    col = rule["row_mag_colour"]
    out = {}
    for r in ok:
        o = [q for q in ok if q is not r]
        if not o:
            continue
        sb = [q["mag"] for q in o if q["band"] == r["band"]]
        db = r["mag"] - float(np.median(sb)) if len(sb) >= 2 else None
        da = r["mag"] - col.get(r["band"], 0.0) - float(np.median([q["mag"] - col.get(q["band"], 0.0) for q in o]))
        out[r["i"]] = dict(d_band=None if db is None else round(db, 2), d_all=round(da, 2),
                           failed=bool((db is not None and abs(db) > rule["row_mag_band"]) or abs(da) > rule["row_mag_all"]))
    return out


def row_tests(ci, cn, rule=RULE):
    """The three per-row tests adopted on 21-22 Nov 2026 (rule2_vet CRITERIA.md), on all rows of a track at once
    (input and new): a failing row (or night) gets ok False and the reason in 'row_test'; rows are changed in place.
    No-op for a rule without the row_* test keys (confirm_v1). -> dict(motion, brightness) for the report."""
    if "row_sharp_ratio" not in rule:
        return {}
    rows = ci + cn
    idx = [dict(r, i=k) for k, r in enumerate(rows)]          # all three on the same set: the rows that passed row_check
    M, Bt = night_motion(idx, rule), brightness(idx, rule)
    bad_n = {x["night"] for x in M if x["failed"]}
    for k, r in enumerate(rows):
        why = [w for w, f in (("sharper than the PSF", r.get("sharp")),
                              ("same-night motion", r.get("ok") and expindex.night(r["mid"], r["site"]) in bad_n),
                              ("brightness", Bt.get(k, {}).get("failed"))) if f]
        if r.get("ok") and why:
            r.update(ok=False, row_test=why)
    return dict(motion=M, brightness={str(k): v for k, v in Bt.items()})


def point_check(x, ra, dec, R, rule=RULE, controls=True, log=print):
    """PSF fit within R of (ra, dec) on exposure x, and the same fit at the control places of the CCD (cached) ->
    dict(status, m, ctl_pass, ctl_n, mid, time_src, ccd)."""
    import tempfile
    key = [x["exposure"], round(ra, 8), round(dec, 8), R, controls, rule["controls"], rule["row_snr"], rule["shape"]]
    k = hashlib.sha1(json.dumps(key + (["prof1"] if "row_sharp_ratio" in rule else [])).encode()).hexdigest()[:20]
    pj = _cache("point", k + ".json")
    if pj.exists():
        return json.loads(pj.read_text())
    out = dict(status="off_ccd")
    with tempfile.TemporaryDirectory(dir=_cache("cut", "x").parent) as tmp:
        fs, status = frames(x, [ra], [dec], tmp, log)
        out["status"] = status if status != "ok" else "off_ccd"
        for fr in fs:
            px, py = fr.sky2pix(ra, dec)
            if not (np.isfinite(px[0]) and 20 < px[0] < fr.r.shape[1] - 20 and 20 < py[0] < fr.r.shape[0] - 20):
                continue
            m = extend.point(fr, ra, dec, R)
            C = []
            if controls:
                c = math.cos(math.radians(dec))
                for dx, dy in extend.CONTROLS[:rule["controls"]]:
                    try:
                        C.append(ok_point(extend.point(fr, ra + dx / 3600 / c, dec + dy / 3600, R), R, rule))
                    except (ValueError, IndexError, np.linalg.LinAlgError):
                        pass
            out = dict(status="measured", m=m, ctl_pass=int(sum(C)), ctl_n=len(C), mid=fr.mid, time_src=fr.time_src,
                       ccd=fr.origin, wcs_rms=fr.wcs_rms)
            if m is not None and "row_sharp_ratio" in rule:
                xy = fr.sky2pix(m["ra"], m["dec"])
                out["prof"] = profile(fr.r, fr.bad, (float(xy[0][0]), float(xy[1][0])), getattr(fr, "star_xy", np.zeros((0, 2))))
            break
    if out["status"] != "fetch_fail":
        net.save(pj, json.dumps(out, default=float))
    return out


def own_exposure(T, mid, rule=RULE, ra=None, dec=None):
    """Index of the table exposure whose mid time is within row_time_match of mid, or None. With the row's position, the
    nearest in time among those whose chips hold it (programmes that take short exposures a minute apart on a grid put
    the nearest one on a neighbouring pointing); none holds it -> the nearest in time, as without a position."""
    d = np.abs(T["mjd_mid"] - mid) * 86400
    k = np.nonzero(d <= rule["row_time_match"])[0]
    if not len(k):
        return None
    if ra is not None and len(k) > 1:
        on = expindex.on_chip(T["inst"][k], np.full(len(k), ra), np.full(len(k), dec), T["ra"][k], T["dec"][k], T["mjd_mid"][k], 0.0) >= 0
        if on.any():
            k = k[on]
    return int(k[np.argmin(d[k])])


def _x(T, j):
    return {c: (float(T[c][j]) if c in expindex.FLOATS else str(T[c][j])) for c in expindex.COLUMNS} | \
        dict(mid=float(T["mjd_mid"][j]), night=expindex.night(float(T["mjd_mid"][j]), str(T["site"][j])))


def static_exposures(T, ra, dec, mid, band, rule=RULE):
    """Other-epoch exposures holding a sky position (|dt| > static_dt, exptime >= static_min_exptime): same band first,
    then longest, then nearest in time; at most static_n."""
    m = (np.abs(T["mjd_mid"] - mid) > rule["static_dt"]) & (T["exptime"] >= rule["static_min_exptime"]) & np.isin(T["inst"], list(CONNECTOR))
    ix = np.nonzero(m)[0]
    if not len(ix):
        return []
    on = expindex.on_chip(T["inst"][ix], np.full(len(ix), ra), np.full(len(ix), dec), T["ra"][ix], T["dec"][ix],
                          T["mjd_mid"][ix], 0.0) >= 0
    ix = ix[on]
    ix = sorted(ix, key=lambda j: (T["band"][j] != band, -float(T["exptime"][j]), abs(float(T["mjd_mid"][j]) - mid)))
    return [_x(T, j) for j in ix[:rule["static_n"]]]


def row_check(rows, T, rule=RULE, log=print):
    """Every row on its own exposure (the table exposure within row_time_match of its time; none -> not_checkable,
    kept as given): a point source within R = clip(3 s68, row_r) of the row and within row_cat_sep of it; for new
    (unused) rows also at most ctl_max of the control places; and no point source at the same sky position on
    static_n exposures of other epochs (a static positive fails the row). rows: dict(ra, dec, mid, kind 'input' |
    'new', s68, band). The final row is the PSF position at the frame's header mid time. -> list of dict."""
    out = []
    for i, q in enumerate(rows):
        R = float(np.clip(3 * q.get("s68", rule["row_s68"]), *rule["row_r"]))
        r = dict(i=i, kind=q.get("kind", "input"), R=R, ra_in=q["ra"], dec_in=q["dec"], mid_in=q["mid"])
        j = own_exposure(T, q["mid"], rule, q["ra"], q["dec"])
        if j is None:
            out.append(dict(r, status="no_exposure", checkable=False, ok=None, ra=q["ra"], dec=q["dec"], mid=q["mid"],
                            sig=q.get("sig", rule["sigma"]), site=q.get("site", "W84"), time_src="as given"))
            continue
        x = _x(T, j)
        c = point_check(x, q["ra"], q["dec"], R, rule, controls=True, log=log)
        m = c.get("m")
        sep = float(images._sep(m["ra"], m["dec"], q["ra"], q["dec"]) * 3600) if m else None
        img_ok = c["status"] == "measured" and ok_point(m, R, rule) and sep <= rule["row_cat_sep"]
        st = []
        if img_ok:
            for y in static_exposures(T, m["ra"], m["dec"], c["mid"], x["band"], rule):
                s = point_check(y, m["ra"], m["dec"], R, rule, controls=False, log=log)
                st.append(dict(exposure=y["exposure"], status=s["status"], positive=s["status"] == "measured" and ok_point(s.get("m"), R, rule)))
        ctl_ok = r["kind"] != "new" or c.get("ctl_pass", 0) <= rule["ctl_max"]
        ok = bool(img_ok and ctl_ok and not any(s["positive"] for s in st))
        r.update(status=c["status"], checkable=True, own_frame=x["exposure"], snr=m and m["snr"], shape=m and m["shape"], cat_sep=sep,
                 ctl_pass=c.get("ctl_pass"), ctl_n=c.get("ctl_n"), static=st, static_measured=sum(s["status"] == "measured" for s in st),
                 static_positive=sum(s["positive"] for s in st), img_ok=bool(img_ok), ok=ok, band=x["band"], site=x["site"])
        if img_ok and "row_sharp_ratio" in rule:
            r.update(prof=c.get("prof"), sharp=sharp(m, c.get("prof"), rule))
        if ok:
            r.update(ra=m["ra"], dec=m["dec"], mid=c["mid"], time_src=c["time_src"], sig=max(m["sig"], rule["sig_floor"]),
                     mag=m.get("mag"), time_check_ms=0.0)
        out.append(r)
    return out


# ---------------------------------------------------------------- joint refit, leave-one-opposition-out (fitv, judge, loso)
def oppositions(mjd, gap):
    """Opposition labels 0, 1, ... of UTC MJDs: a new one after a gap > gap days (not calendar years)."""
    mjd = np.asarray(mjd, float)
    o = np.argsort(mjd)
    lab = np.empty(len(mjd), int)
    lab[o] = np.cumsum(np.r_[True, np.diff(mjd[o]) > gap]) - 1
    return lab


def _a_sig(o):
    """Barycentric a and its 1-sigma from the fit covariance (numerical Jacobian)."""
    f = lambda s: orbit.elements(s[:3], s[3:])["a"]
    s0 = o.state
    a = f(s0)
    J = np.array([(f(s0 + h) - f(s0 - h)) / (2 * h[k]) for k, h in enumerate(np.diag(np.maximum(np.abs(s0) * 1e-7, 1e-12)))])
    return float(a), float(np.sqrt(max(J @ o.cov @ J, 0.0)))


def _fit(rows, rule, backend, weights=None, start=None, seed=None):
    """One fit of rows (dict ra, dec, mid, sig, site) -> (orbit, residual per row ["], used mask, info)."""
    sig = np.array([max(r["sig"], rule["sig_floor"]) for r in rows]) if weights is None else np.asarray(weights, float)
    if backend == "findorb":
        from .external import findorb_fit
        obs = [dict(mjd=r["mid"], ra=r["ra"], dec=r["dec"], rmsRA=s, rmsDec=s, stn=r["site"], astCat="Gaia3") for r, s in zip(rows, sig)]
        res = findorb_fit(obs, rule["sigma"], seed=seed)
        if res is None:
            return None, None, None, {}
        o, info = res
        order = np.argsort([r["mid"] for r in rows], kind="stable")
        rr = np.empty(len(rows))
        rr[order] = np.hypot(*o.residuals.T)
        used = np.ones(len(rows), bool)
        used[order[info["findorb"]["rejected"]]] = False
        f = info["findorb"]
        a, asig = f["elements_helio"].get("a"), f["elements_helio"]["sigma"].get("a")
        return o, rr, used, dict(rms=f.get("rms_used_arcsec"), a=a, a_sig=asig, backend="findorb", ephemeris=f.get("ephemeris"),
                                 seed=f.get("seed"))
    arc = orbit.Arc([r["mid"] for r in rows], [r["ra"] for r in rows], [r["dec"] for r in rows], sig, [r["site"] for r in rows])
    o = None
    if start is not None:
        from .lov import _local
        o = _local(arc, start.x0, start.v0)
    o = o or orbit.fit(arc, rule["r_min"], rule["r_max"])
    if o is None:
        return None, None, None, {}
    rr = np.hypot(*o.residuals.T)
    used = rr <= np.maximum(4 * sig, rule["other_res_max"])       # the internal fitter's rejection: > max(4 sigma, 1")
    a, asig = _a_sig(o)
    rms = float(np.sqrt(np.mean(rr[used] ** 2) / 2)) if used.any() else None      # per coordinate, as Find_Orb's rms
    return o, rr, used, dict(rms=rms, a=a, a_sig=asig, backend="internal")


SEED_USED = 0.8     # a Find_Orb fit keeping fewer of the rows is redone seeded (audit 21 Nov, c6); fitting procedure, not a rule key


def joint(rows, rule=RULE, backend="internal"):
    """Joint fit of the kept rows; rows the fitter rejects are removed once and the fit redone, never iterated
    (judge.py). rms = sqrt(mean(dRA^2 + dDec^2) / 2) over the rows used, per coordinate as Find_Orb's (with Find_Orb:
    its own). A fit with rms exactly 0 fails. -> dict(orbit, used, count, rms, max, dropped, a, a_sig, bound)."""
    if len(rows) < 3:
        return dict(ok=False, why="fewer than 3 rows", count=len(rows))
    o, rr, used, info = _fit(rows, rule, backend)
    if backend == "findorb" and o is not None and used.sum() < SEED_USED * len(rows):
        # an unseeded Find_Orb fit that keeps < 80 % of the rows may sit in a false minimum (the survey's GCT0283/0285):
        # redo it from the internal two-body orbit; still < 80 % -> no fit (never one removal on a bad orbit)
        oi = _fit(rows, rule, "internal")[0]
        seed = None if oi is None else [oi.t0] + list(orbit.convert(oi.state, oi.t0, orbit.ECLIPTIC, orbit.HELIOCENTRIC))
        o, rr, used, info = _fit(rows, rule, backend, seed=seed) if seed else (None, None, None, {})
        if o is None or used.sum() < SEED_USED * len(rows):
            return dict(ok=False, why=f"Find_Orb keeps < {SEED_USED:.0%} of the rows, also seeded", count=len(rows))
    dropped = []
    if o is not None and not used.all():
        dropped = [rows[k]["mid"] for k in np.flatnonzero(~used)]
        rows = [r for r, u in zip(rows, used) if u]
        o, rr, used, info = _fit(rows, rule, backend)
    if o is None:
        return dict(ok=False, why="no orbit", count=len(rows), dropped=dropped)
    rms = info["rms"]
    a, asig = info.get("a"), info.get("a_sig")
    bound = bool(o.bound and a is not None and a > 0)
    return dict(ok=True, orbit=o, rows=rows, used=int(used.sum()), count=len(rows), rms=rms, max=float(rr[used].max()), seed=info.get("seed"),
                residuals=[round(float(v), 3) for v in rr], dropped=dropped, a=a, a_sig=asig, bound=bound,
                backend=info["backend"], rms_zero=bool(rms is not None and (rms < 1e-3 or int(used.sum()) <= 3)))   # 3 rows fit 6 unknowns exactly: no test


def loso(rows, rule=RULE, backend="internal", full=None, seed=None):
    """Leave-one-opposition-out: each opposition (gap > season_gap) left out in turn, the others predict its rows
    (internal: a local fit from the full orbit; findorb: its rows weighted 999", started from the full fit's ``seed``
    as loso.py). -> [dict(opp, first, n, pred_max, rms_rest, passed)]."""
    lab = oppositions([r["mid"] for r in rows], rule["season_gap"])
    out = []
    for y in sorted(set(lab.tolist())):
        m = lab == y
        if backend == "findorb":
            w = [999.0 if k else max(r["sig"], rule["sig_floor"]) for r, k in zip(rows, m)]
            o, rr, used, info = _fit(rows, rule, backend, weights=w, seed=seed)
            p = rr[m] if o is not None else None
            rest = info.get("rms")
        else:
            keep = [r for r, k in zip(rows, m) if not k]
            o, rr, used, info = _fit(keep, rule, backend, start=full) if len(keep) >= 3 else (None, None, None, {})
            p = None
            if o is not None:
                R, D = zip(*[predict(dict(state=o.state, t0=o.t0), r["mid"], r["site"]) for r, k in zip(rows, m) if k])
                q = [r for r, k in zip(rows, m) if k]
                p = images._sep(np.array(R), np.array(D), np.array([r["ra"] for r in q]), np.array([r["dec"] for r in q])) * 3600
            rest = info.get("rms")
        out.append(dict(opp=int(y), first=float(min(r["mid"] for r, k in zip(rows, m) if k)), n=int(m.sum()),
                        pred_max=None if p is None else round(float(np.max(p)), 3), rms_rest=rest,
                        passed=bool(p is not None and np.max(p) <= rule["loso_max"])))
    return out


def foreign_rows(checked, o, rule=RULE):
    """Failed input rows compared with the final orbit (resid.py): one farther than foreign_row ["] may not belong."""
    out = []
    for r in checked:
        if r.get("ok") is False and r["kind"] == "input":
            ra, de = predict(dict(state=o.state, t0=o.t0), r["mid_in"], r.get("site", "W84"))
            d = float(images._sep(ra, de, r["ra_in"], r["dec_in"]) * 3600)
            out.append(dict(i=r["i"], sep=round(d, 3), possible_foreign=d > rule["foreign_row"]))
    return out


# ---------------------------------------------------------------- the tiers
def bar(inp, new, J, L, identity, registry, complete, rule=RULE):
    """The registration bar (INDEP_REG), item by item -> dict(item: dict(ok, value, need)). inp / new: row_check
    results of the input rows and of the new rows; J: joint; L: loso of the kept rows."""
    g = rule["season_gap"]
    ok_in = [r for r in inp if r.get("ok")]
    ok_new = [r for r in new if r.get("ok")]
    opp_in = len(set(oppositions([r["mid"] for r in ok_in], g).tolist())) if ok_in else 0
    in_nights = {expindex.night(r["mid"], r["site"]) for r in ok_in}
    un_nights = sorted({expindex.night(r["mid"], r["site"]) for r in ok_new} - in_nights)
    kept = ok_in + ok_new
    opp_all = len(set(oppositions([r["mid"] for r in kept], g).tolist())) if kept else 0
    fit_ok = bool(J.get("ok") and J["rms"] is not None and not J["rms_zero"] and J["rms"] <= rule["rms_max"] and J["bound"]
                  and J["a_sig"] is not None and J["a_sig"] < rule["asig_frac"] * J["a"])
    if opp_all >= rule["loso_from_opp"]:
        worst = max([x["pred_max"] for x in L if x["pred_max"] is not None], default=None)
        i4 = dict(ok=bool(L and all(x["passed"] for x in L)), value=worst, need=f"<= {rule['loso_max']}\" (leave-one-opposition-out)")
    else:
        i4 = dict(ok=len(un_nights) >= rule["unused_nights_2opp"], value=len(un_nights),
                  need=f">= {rule['unused_nights_2opp']} unused nights (2 oppositions)")
    ident = identity.get("status") == "none_found" and registry.get("status") == "checked" and not registry.get("duplicates")
    return {"1_images": dict(ok=opp_in >= rule["opp_min"], value=opp_in, need=f">= {rule['opp_min']} oppositions of input rows on their images"),
            "2_unused": dict(ok=len(un_nights) >= rule["unused_nights_min"], value=len(un_nights), need=f">= {rule['unused_nights_min']} confirmed unused night"),
            "3_fit": dict(ok=fit_ok, value=dict(rms=J.get("rms"), bound=J.get("bound"), a=J.get("a"), a_sig=J.get("a_sig")),
                          need=f"rms <= {rule['rms_max']}\", sigma_a < {rule['asig_frac']} a, rms > 0"),
            "4_arc": i4,
            "5_static": dict(ok=not any(r.get("static_positive") for r in kept), value=sum(bool(r.get("static_positive")) for r in kept), need="0"),
            "6_identity": dict(ok=ident, value=dict(identity=identity.get("status"), registry=registry.get("status")), need="none_found, registry checked"),
            "7_complete": dict(ok=bool(complete), value=bool(complete), need="no failed fetch")}


def tier(B, S, testable):
    """The image tier: full_bar | stack_confirmed | probable | not_confirmed | not_testable. B: bar(); S: stack_rule()
    or None. probable (narrow): items 1, 3 and 5 hold, the identity is not a match, only the unused-night items (2, 4
    on two oppositions) fail; a failed leave-one-opposition-out is evidence against."""
    fails = [k for k, v in B.items() if not v["ok"]]
    if not fails:
        return "full_bar", []
    if S and S["passed"]:
        return "stack_confirmed", fails
    loso_failed = "4_arc" in fails and "leave-one" in B["4_arc"]["need"]
    if set(fails) <= {"2_unused", "4_arc", "6_identity", "7_complete"} and not loso_failed and \
            not str(B["6_identity"]["value"]["identity"]).startswith("known:") and {"2_unused", "4_arc"} & set(fails):
        return "probable", fails
    if not testable and not B["1_images"]["value"]:
        return "not_testable", fails
    return "not_confirmed", fails


def verdict(t, identity, registry, complete, J):
    """Verdict string from the tier and the overrides (identity, duplicates, incomplete, no bound orbit)."""
    s = identity.get("status", "")
    if s.startswith(("known:", "possible:", "undecided:")):
        return s
    if registry.get("duplicates"):
        return f"duplicate:{registry['duplicates'][0]}"
    if J.get("ok") and not J.get("bound") and t in ("not_confirmed", "not_testable"):
        return "no_bound_orbit"
    if not complete and t in ("not_confirmed", "not_testable", "probable"):
        return "incomplete"
    return t


# ---------------------------------------------------------------- identity glue, rates, the whole run
def identify(rows, rule=RULE, backend="internal", mpc=None, log=print):
    """Known-object check of the kept rows against the MPC orbits of the files ``mpc`` (paths; known.mpc_file) ->
    dict(status none_found | known:<designation> | possible:<designation> | undecided:<designations> | not_run, rule, pairs)."""
    if not mpc:
        return dict(status="not_run")
    from . import known
    arc = orbit.Arc([r["mid"] for r in rows], [r["ra"] for r in rows], [r["dec"] for r in rows],
                    [max(r["sig"], rule["sig_floor"]) for r in rows], [r["site"] for r in rows])
    our = [dict(mjd=r["mid"], ra=r["ra"], dec=r["dec"], rmsRA=r["sig"], rmsDec=r["sig"], stn=r["site"], astCat="Gaia3") for r in rows]
    C = known.mpc_orbits([str(p) for p in mpc], Q_min=rule["Q_min"])
    K = known.check(arc, C, backend=backend, our_obs=our, rules=dict(known.CHECK, **{k: rule[k] for k in rule if k in known.CHECK}),
                    r_min=rule["r_min"], r_max=rule["r_max"], log=log)
    pairs = [dict(desig=p["desig"], match=p["match"], rule=p.get("joint", {}).get("rule", "strict" if p["match"] else None),
                  link_rms=p["link"]["rms"], joint_rms=p.get("joint", {}).get("rms")) for p in K.get("pairs", [])]
    if K.get("matches"):
        return dict(status=f"known:{K['matches'][0]}", pairs=pairs, backend=backend)
    if K.get("status") == "undecided":                          # a failed joint fit, or none run: never none_found
        return dict(status="undecided:" + (",".join(K["undecided"]) or "no_joint_fit"), pairs=pairs, backend=backend)
    screened = [p for p in K.get("pairs", []) if "joint" in p]
    if screened and backend != "findorb":
        return dict(status=f"possible:{screened[0]['desig']}", pairs=pairs, backend=backend)
    return dict(status="none_found", pairs=pairs, backend=backend)


def rates(p, modified, twins_run, nulls_run):
    """The control and known-object rates printed beside every verdict: this run, and the preset's measured ones."""
    if modified:
        return dict(rule_sha256=None, modified=True, preset="not valid for a modified rule", twins=dict(this_run=twins_run),
                    nulls=dict(this_run=nulls_run))
    r = p["rates"]
    return dict(rule_sha256=p["rule_sha256"], modified=False, source=r["source"],
                twins=dict(this_run=twins_run, preset=r["twins"]["preset"], upper95=round(1 - 0.05 ** (1 / r["twins"]["preset"][1]), 3)),
                nulls=dict(this_run=nulls_run, preset_per_track=r["nulls"]["preset_per_track"]),
                knowns=dict(preset=r["knowns"]["preset"], preset_all=r["knowns"]["preset_all"], bin=r["knowns"]["bin"]))


def run(det, T, name="trk", rule_over=None, twins=4, backend="internal", registry=None, mpc=None, dry_run=False,
        bulk_ok=False, bulk_ccds=500, check_rows=True, search_mode=True, preset=PRESET, log=print):
    """`orbitsift confirm` on one track: det = [[ra, dec, UTC mjd, V or None], ...], T = expindex table. Strict
    outbound mode for the whole process; refuses without a contact (ValueError). check_rows=False stops after the stack
    stage (no row checks, fit or identity: the stack-only validation arm). -> report dict."""
    net.settings["strict"] = True
    if not net.contact():
        raise ValueError("no contact for the User-Agent: set [net] contact (or ORBITSIFT_CONTACT): archives ask who runs this")
    rule, p, modified = load_rule(rule_over, preset)
    st = start(det, rule, T=T)
    rep = dict(name=name, rule_sha256=growth.rule_sha(rule), modified=modified, outbound="ids_only", time_check=st["time_check"])
    if st["orbit"] is None:
        return dict(rep, verdict="no_bound_orbit", tier="not_testable")
    pl = plan(st, T, rule)
    rep.update(H=round(st["H"], 2), H_flag=st["H_flag"], fit_rms=round(st["fit_rms"], 3),
               plan=dict(exposures=pl["exposures"], search=len(pl["search"]), own=len(pl["own"]), listed=len(pl["listed"]),
                         n_eligible_exp=pl["n_eligible_exp"], n_eligible_nights=pl["n_eligible_nights"], testable=pl["testable"]),
               hsc=[x["exposure"] for x in pl["exposures"] if x["inst"] == "HSC"])
    n_ccd = sum(x["inst"] in CONNECTOR for x in pl["exposures"]) + len(st["used_mjd"]) * (1 + rule["static_n"]) + \
        (sum(x["inst"] in CONNECTOR for x in pl["search"]) if search_mode else 0)      # search mode fetches every exposure it lists
    if n_ccd > bulk_ccds and not bulk_ok:
        raise ValueError(f"{n_ccd} CCDs to download: write to the archive first, then pass --bulk-ok")
    if dry_run:
        return dict(rep, dry_run=True, ccds_at_most=n_ccd)
    shifts = [(0.0, 0.0)] + twin_offsets(twins, rule)
    Rs, Zs = [dict() for _ in shifts], [dict() for _ in shifts]
    complete = True
    for x in pl["exposures"]:
        if x["inst"] not in CONNECTOR:
            continue
        for i, (r, z) in enumerate(measure(x, st, rule, shifts, log)):
            Rs[i][x["exposure"]] = r
            if z is not None:
                Zs[i][x["exposure"]] = z
            complete &= r["status"] != "fetch_fail"
    F = [features(R, Z, rule) for R, Z in zip(Rs, Zs)]
    S = [stack_rule(f, rule) for f in F]
    log(f"{name}: stack S/N {F[0]['snr_tot']}, jk {F[0]['jk']}, centroid {F[0]['off']} on {F[0]['nights']} nights -> "
        f"{'passes' if S[0]['passed'] else 'fails ' + ','.join(S[0]['failed'])}")
    inp = [dict(ra=float(a), dec=float(d), mid=float(m), kind="input", s68=rule["row_s68"], sig=rule["sigma"], site="W84")
           for a, d, m in zip(st["arc"].ra, st["arc"].dec, st["used_mjd"])]
    new = [dict(ra=q["ra"], dec=q["dec"], mid=q["mjd_mid"], kind="new", s68=max(q["sig"], rule["sig_floor"]) / 2, sig=q["sig"],
                site=q["site"]) for q in positions(Rs[0], rule)] if S[0]["passed"] else []
    if not check_rows:
        tw = [s["passed"] for f, s in zip(F[1:], S[1:]) if f["nights"] >= rule["testable_nights"]]
        return dict(rep, verdict="stack_confirmed" if S[0]["passed"] else "not_confirmed" if pl["testable"] else "not_testable",
                    tier=None, complete=complete, stack=dict(features={k: v_ for k, v_ in F[0].items() if k != "null"}, rule=S[0]),
                    twins=[dict(offset=sh, passed=s["passed"], testable=f["nights"] >= rule["testable_nights"])
                           for sh, f, s in zip(shifts[1:], F[1:], S[1:])],
                    rates=rates(p, modified, [sum(tw), len(tw)], [S[0]["null_pass"], S[0]["null_tracks"]]),
                    requests=dict(net.COUNTS), halvings=list(net.EVENTS))
    sx = [search(x, st, st["S"], rule, log) for x in pl["search"] if x["inst"] in CONNECTOR] if search_mode else []
    complete &= not any(r["status"] == "fetch_fail" for r in sx)
    acc, _ = accept_search([dict(q, sig=rule["sigma"]) for q in inp], search_rows(sx, st, rule), rule, backend)
    new += [dict(r, kind="new", s68=max(r["sig"], rule["sig_floor"]) / 2) for r in acc]
    ci, cn = row_check(inp, T, rule, log), row_check(new, T, rule, log)
    complete &= not any(r.get("status") == "fetch_fail" for r in ci + cn)
    rt = row_tests(ci, cn, rule)
    kept =[dict(ra=r["ra"], dec=r["dec"], mid=r["mid"], sig=r["sig"], site=r["site"]) for r in ci + cn if r.get("ok")] + \
        [dict(ra=r["ra"], dec=r["dec"], mid=r["mid"], sig=r["sig"], site=r["site"]) for r in ci if r["status"] == "no_exposure"]
    J = joint(kept, rule, backend)
    L = loso(J["rows"], rule, backend, J["orbit"], J.get("seed")) if J.get("ok") and len(set(oppositions([r["mid"] for r in J["rows"]], rule["season_gap"]).tolist())) >= rule["loso_from_opp"] else []
    fin = J["rows"] if J.get("ok") else kept
    few = len(fin) < 3                                   # no orbit from fewer than 3 rows: nothing to identify
    ident = dict(status="not_run", why="fewer than 3 rows") if few else identify(fin, rule, backend, mpc, log)
    reg = dict(status="not_run", why="fewer than 3 rows") if few else dict(status="not_run")
    if registry and not few:
        from . import known
        reg = known.registry_check(fin, J.get("orbit"), registry,
                                   {k: rule[k] for k in rule if k in known.CHECK}, log)
    B = bar(ci, cn, J, L, ident, reg, complete, rule)
    t, fails = tier(B, S[0], pl["testable"])
    v = verdict(t, ident, reg, complete, J)
    tw = [s["passed"] for f, s in zip(F[1:], S[1:]) if f["nights"] >= rule["testable_nights"]]
    rep.update(verdict=v, tier=t, failed=fails, bar=B, complete=complete, stack=dict(features={k: v_ for k, v_ in F[0].items() if k != "null"},
               rule=S[0]), twins=[dict(offset=sh, passed=s["passed"], testable=f["nights"] >= rule["testable_nights"]) for sh, f, s in zip(shifts[1:], F[1:], S[1:])],
               measurements=Rs[0], search=[{k: v for k, v in r.items() if k != "hits"} | dict(n_hits=len(r.get("hits", []))) for r in sx],
               rows_input=ci, rows_new=cn, row_tests=rt, identity=ident, registry=reg, catalogue_search="not_run",
               joint={k: v_ for k, v_ in J.items() if k not in ("orbit", "rows")}, loso=L,
               foreign_rows=foreign_rows(ci, J["orbit"], rule) if J.get("ok") else [],
               rates=rates(p, modified, [sum(tw), len(tw)], [S[0]["null_pass"], S[0]["null_tracks"]]),
               requests=dict(net.COUNTS), halvings=list(net.EVENTS), look="pending" if t == "stack_confirmed" else None)
    return rep


# ---------------------------------------------------------------- search mode for clouds of 1-60" (PREREG_OTHERARCH)
def _merge(P, r):
    """Points (n, 2) [deg] with duplicates within r ["] merged (cfm.pts)."""
    keep = []
    for a, d in P:
        if all(3600 * math.hypot((a - k[0]) * math.cos(math.radians(d)), d - k[1]) > r for k in keep):
            keep.append((a, d))
    return np.array(keep).reshape(-1, 2)


def _hits(fr, P, rule, R=None):
    """Distinct point sources (> s_merge apart) with S/N >= row_snr and shape in the window from PSF fits at P."""
    found = []
    for a, d in P:
        try:
            m = extend.point(fr, a, d, rule["fit_radius"])
        except (ValueError, IndexError, np.linalg.LinAlgError):
            m = None
        if ok_point(m, rule["fit_radius"], rule) and all(
                3600 * math.hypot((m["ra"] - f["ra"]) * math.cos(math.radians(d)), m["dec"] - f["dec"]) > rule["s_merge"] for f in found):
            found.append(m)
    return found


def search(x, st, S, rule=RULE, log=print):
    """One exposure in search mode: PSF fits at every clone position (merged within s_merge), hits = sources within
    max(1", q99 + s_offset_pad) of the nominal place; the same cloud rotated by 180 deg about the nominal place and
    shifted by (+-90", 0), (0, +-90") as control arms (clean = mean hits <= s_ctl_mean). -> dict."""
    import tempfile
    Rc, Dc = orbit.predict(S, st["t0"], np.array([x["mid"]]), x["site"])
    Rc, Dc = Rc[:, 0], Dc[:, 0]
    P = _merge(np.c_[Rc, Dc], rule["s_merge"])
    c = math.cos(math.radians(Dc[0]))
    lim = max(1.0, x["q99"] + rule["s_offset_pad"])
    out = dict(exposure=x["exposure"], q99=x["q99"], n_points=len(P), status="off_ccd")
    with tempfile.TemporaryDirectory(dir=_cache("cut", "x").parent) as tmp:
        fs, status = frames(dict(x, pad=max(160.0, 3 * x["q99"] + 150.0)), Rc[:1], Dc[:1], tmp, log)
        out["status"] = status if status != "ok" else "off_ccd"
        for fr in fs:
            H = [h for h in _hits(fr, P, rule) if images._sep(h["ra"], h["dec"], Rc[0], Dc[0]) * 3600 <= lim]
            ctl = [len(_hits(fr, np.c_[2 * Rc[0] - P[:, 0] + ox / 3600 / c, 2 * Dc[0] - P[:, 1] + oy / 3600], rule))
                   for ox, oy in ((90, 0), (-90, 0), (0, 90), (0, -90))]
            out.update(status="measured", hits=[dict(h, mid=fr.mid, site=fr.site, time_src=fr.time_src) for h in H], ctl_hits=ctl,
                       clean=bool(np.mean(ctl) <= rule["s_ctl_mean"]))
            break
    return out


def search_rows(results, st, rule=RULE):
    """Rows from search mode: a hit counts only on a clean exposure and with a hit on another exposure of the same night
    within s_same_night after the predicted motion is removed. -> list of rows (ra, dec, mid, sig, site)."""
    good = [(r, h) for r in results if r.get("clean") for h in r.get("hits", [])]
    out = []
    for r, h in good:
        n = expindex.night(h["mid"], h["site"])
        ra0, de0 = predict(st, h["mid"], h["site"])
        for r2, h2 in good:
            if r2 is r or expindex.night(h2["mid"], h2["site"]) != n:
                continue
            ra1, de1 = predict(st, h2["mid"], h2["site"])
            d = images._sep(h2["ra"] - (ra1 - ra0), h2["dec"] - (de1 - de0), h["ra"], h["dec"]) * 3600
            if d <= rule["s_same_night"]:
                out.append(dict(ra=h["ra"], dec=h["dec"], mid=h["mid"], sig=max(h["sig"], rule["sig_floor"]), site=h["site"], snr=h["snr"]))
                break
    return out


def accept_search(base, new, rule=RULE, backend="internal"):
    """Search-mode rows accepted by a joint fit with the existing rows: every new row's residual <= other_res_max, rms
    <= other_rms_max, no existing row rejected (PREREG_OTHERARCH 6)."""
    if not new:
        return [], None
    J = joint(base + new, rule, backend)
    if not J.get("ok") or J["dropped"] or J["rms"] is None:
        return [], J
    res = J["residuals"][len(base):]
    ok = J["rms"] <= rule["other_rms_max"] and all(v <= rule["other_res_max"] for v in res)
    return (new if ok else []), J
