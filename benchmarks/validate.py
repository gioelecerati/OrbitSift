"""Validation on known objects: how often OrbitSift finds them, how many false links it makes, how good its
orbits, astrometry, precovery and dynamics are, and whether its uncertainties are honest.

    python benchmarks/validate.py             # offline, from benchmarks/fixtures/validation -> docs/VALIDATION.md
    python benchmarks/validate.py --quick     # a minimal subset with the thresholds (tests/test_validation.py)
    python benchmarks/validate.py --refresh   # re-download the NSC DR2 fixtures and the JPL truth (network)
    python benchmarks/validate.py --select    # re-pick tiles and objects from JPL SBDB + the NSC DR2 exposure list
    python benchmarks/validate.py --forced    # forced measurements on DECam CCDs vs JPL (network, CCDs not kept)
    python benchmarks/validate.py --extend    # extend from a short arc with archival images (network; keeps the cutouts)
    python benchmarks/validate.py --multiyear FIXTURE --kernel de440s.bsp   # multi-year linker (A2) on the public fixture:
                                              # recall of its DES objects, shift controls, identity with the survey's code

Inputs are public: NSC DR2 single-night objects and exposures (Astro Data Lab), and for designated objects
only, JPL SBDB elements and JPL Horizons positions and osculating elements (the truth). Tiles and objects
were chosen by --select from JPL predictions and the NSC exposure list alone, before the linker ran on them
(rules in SELECT). The offline run uses no network (any attempt raises).
"""
import argparse
import atexit
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("ORBITSIFT_SRC") or str(HERE.parent / "src"))
USER_CACHE = os.environ.get("ORBITSIFT_CACHE")
os.environ["ORBITSIFT_CACHE"] = TMP = tempfile.mkdtemp(prefix="orbitsift-val-")
atexit.register(shutil.rmtree, TMP, True)

from orbitsift import catalog, config, dynamics, known, link, net, orbit, precovery, tiles, vet  # noqa: E402

FIX = HERE / "fixtures" / "validation"
BENCH_CACHE = HERE / "fixtures" / "cache"
DOC = HERE.parent / "docs" / "VALIDATION.md"
LINK = dict(config.DEFAULTS["link"])
VET = dict(config.DEFAULTS["vet"])
MATCH = 2.0            # arcsec: an NSC single-night object is the known object if within this of JPL Horizons
SELECT = dict(seed=2026, min_abs_b=20.0, max_orphans=150000, v_margin=0.5, tile_nights=6, tile_window_nights=4, tiles={(30, 38): 5, (38, 50): 5, (50, 100): 4}, orbit_per_bin=3,
              orbit_bins=[(25, 30), (30, 40), (40, 48), (48, 1000)], min_seasons=3, min_nights=12, vmax=23.0,
              always=["2011 MV11", "2014 QX441"])
# Regression floors, set just below the values measured on 2026-10-31 (not targets): the full run reports them and
# the quick subset (tests/test_validation.py) must meet them too.
THRESHOLDS = dict(recall_linked=0.80, recall_survives=0.40, control_survivors_per_deg2=0.5, orbit_long_da_rel=0.001,
                  orbit_long_di_deg=0.001, astrometry_rms=0.15, precovery_found=0.5, calib_3sigma=0.70)
DISTANT = FIX / "distant.json"        # hook: distant objects / sednoids, measured separately (see report)


# ---------------------------------------------------------------- small helpers
def hz_target(pdes):
    return f"{pdes};" if str(pdes).isdigit() else f"DES={pdes};"


def hz(pdes, mjd):
    """JPL Horizons RA, Dec, distance, V (known.horizons) at UTC MJDs, each distinct time asked once."""
    u, inv = np.unique(np.round(np.asarray(mjd, float), 8), return_inverse=True)
    return known.horizons(hz_target(pdes), u)[inv]


def sep(ra1, dec1, ra2, dec2):
    """Per-coordinate offsets [arcsec] (dRA cos Dec, dDec)."""
    return ((np.asarray(ra1) - ra2 + 180) % 360 - 180) * np.cos(np.radians(dec2)) * 3600, (np.asarray(dec1) - dec2) * 3600


def seasons(mjd, gap=120.0):
    """Indices split into observing seasons (gaps > gap days)."""
    o = np.argsort(mjd)
    cut = np.flatnonzero(np.diff(np.asarray(mjd)[o]) > gap) + 1
    return np.split(o, cut)


def linkable(nights, dtmax=LINK["dtmax"]):
    t = np.unique(nights)
    return bool(len(t) >= 4 and max(((t >= a) & (t <= a + dtmax)).sum() for a in t) >= 3)


def load(name):
    return json.loads((FIX / name).read_text())


def save(name, obj):
    (FIX / name).write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


def offline():
    def no(*a, **k):
        raise RuntimeError("validate.py offline: a fixture is missing (run with --refresh)")
    net.fetch = no


def fresh_cache(*dirs):
    d = Path(os.environ["ORBITSIFT_CACHE"])
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for s in dirs:
        shutil.copytree(s, d, dirs_exist_ok=True)


def horizons_elements(target, jd_tdb):
    """Heliocentric osculating ecliptic J2000 elements from Horizons at JD TDB -> list of dict(a, e, i, node, peri, M)."""
    out = []
    for k in range(0, len(jd_tdb), 40):
        p = {"format": "json", "COMMAND": f"'{target}'", "CENTER": "'500@10'", "EPHEM_TYPE": "ELEMENTS",
             "TLIST": " ".join(f"{x:.9f}" for x in jd_tdb[k:k + 40]), "TIME_TYPE": "TDB", "REF_PLANE": "ECLIPTIC",
             "REF_SYSTEM": "ICRF", "CSV_FORMAT": "YES", "OBJ_DATA": "NO", "OUT_UNITS": "AU-D"}
        res = json.loads(net.fetch(f"{known.HORIZONS}?{urllib.parse.urlencode(p)}", timeout=120))["result"]
        if "$$SOE" not in res:
            raise net.ServiceError("Horizons: " + res[:300])
        for line in res.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
            c = [x.strip() for x in line.split(",")]
            out.append(dict(jd=float(c[0]), e=float(c[2]), i=float(c[4]), node=float(c[5]), peri=float(c[6]), M=float(c[9]),
                            a=float(c[11])))
    return out


def sbdb():
    q = urllib.parse.urlencode({"fields": "full_name,pdes,a,e,i,om,w,ma,epoch,H,q,data_arc,n_obs_used,condition_code",
                                "full-prec": "true", "sb-cdata": json.dumps({"OR": ["a|GT|30", "q|GT|25"]})})
    d = json.loads(net.fetch(f"https://ssd-api.jpl.nasa.gov/sbdb_query.api?{q}", timeout=300))
    rows = [dict(zip(d["fields"], r)) for r in d["data"]]
    out = []
    for r in rows:
        try:
            el = [float(r[k]) for k in ("a", "e", "i", "om", "w", "ma", "epoch", "H")]
        except (TypeError, ValueError):
            continue
        if 0 < el[1] < 1 and el[0] > 0:
            out.append(dict(name=r["full_name"].strip(), pdes=r["pdes"], el=el, cc=r["condition_code"]))
    return out


def all_exposures():
    """Every NSC DR2 DECam exposure (one ~36 MB download, cached; not a fixture)."""
    rows = catalog.cached("exposures_all_c4d", "SELECT exposure, mjd, ra, dec, filter, exptime, depth95 FROM nsc_dr2.exposure "
                                               "WHERE instrument = 'c4d'")
    g = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])
    return dict(name=np.array([r["exposure"] for r in rows]), mjd=g("mjd"), ra=g("ra"), dec=g("dec"),
                filt=np.array([r["filter"] for r in rows]), exptime=g("exptime"), depth=g("depth95"))


def two_body(objs, mjd):
    """Two-body (barycentric) RA, Dec, distance and V of SBDB objects at UTC MJDs, no light time -> (k, m) arrays."""
    jd, obs = orbit.observer(mjd)
    RA, DE, D, V = (np.empty((len(objs), len(mjd))) for _ in range(4))
    groups = {}
    for k, o in enumerate(objs):
        groups.setdefault(o["el"][6], []).append(k)
    for t0, ks in groups.items():
        S = np.array([orbit.state_from_elements(*objs[k]["el"][:6], t0) for k in ks])
        for c in range(0, len(ks), 400):
            kk = ks[c:c + 400]
            X = orbit.kepler(S[c:c + 400, :3], S[c:c + 400, 3:], jd - t0)
            P = X - obs[None]
            d = np.linalg.norm(P, axis=-1)
            RA[kk] = np.degrees(np.arctan2(P[..., 1], P[..., 0])) % 360
            DE[kk] = np.degrees(np.arcsin(P[..., 2] / d))
            D[kk] = d
            H = np.array([objs[k]["el"][7] for k in kk])[:, None]
            V[kk] = H + 5 * np.log10(np.linalg.norm(X, axis=-1) * d)
    return RA, DE, D, V


# ---------------------------------------------------------------- --select
def select():
    """Pick the validation tiles and orbit objects from JPL predictions and the NSC exposure list only."""
    from astropy.coordinates import SkyCoord
    objs = sbdb()
    ex = all_exposures()
    vl = catalog.vlimit(ex)
    nt = catalog.night(ex["mjd"])
    nights, inv = np.unique(nt, return_inverse=True)
    nmjd = np.array([ex["mjd"][inv == k].mean() for k in range(len(nights))])
    print(f"SBDB: {len(objs)} objects with a > 30 or q > 25 AU; NSC DR2 DECam: {len(ex['mjd'])} exposures, {len(nights)} nights")
    RA, DE, D, V = two_body(objs, nmjd)
    U = orbit.unit(ex["ra"], ex["dec"])
    cosr = np.cos(np.radians(tiles.DECAM_RADIUS))
    cov = np.zeros(RA.shape, bool)
    for k in range(len(nights)):
        e = np.flatnonzero(inv == k)
        hit = (orbit.unit(RA[:, k], DE[:, k]) @ U[e].T > cosr) & (vl[e][None] > V[:, k:k + 1] + SELECT["v_margin"])
        cov[:, k] = hit.any(1)
    cand_tiles, per_obj = {}, []
    for j, o in enumerate(objs):
        ks = np.flatnonzero(cov[j])
        per_obj.append(ks)
        by = {}
        for k in ks:
            by.setdefault(tiles.tile(RA[j, k], DE[j, k])["id"], []).append(k)
        for tid, kk in by.items():
            t_ = nights[kk]
            if len(kk) >= SELECT["tile_nights"] and max(((t_ >= a) & (t_ <= a + LINK["dtmax"])).sum() for a in t_) >= SELECT["tile_window_nights"]:
                t = tiles.tile(RA[j, kk[0]], DE[j, kk[0]])
                cand_tiles.setdefault(tid, dict(tile=[t["ra0"] + 0.5, t["dec0"] + 0.5], objects=[]))["objects"].append(
                    dict(name=o["name"], nights=len(kk), dist=float(np.median(D[j, kk])), V=float(np.median(V[j, kk]))))
    ids = sorted(cand_tiles)
    b = SkyCoord([cand_tiles[i]["tile"][0] for i in ids], [cand_tiles[i]["tile"][1] for i in ids], unit="deg").galactic.b.deg
    ids = [i for i, bb in zip(ids, b) if abs(bb) >= SELECT["min_abs_b"]]
    chosen = []
    for (lo, hi), n in SELECT["tiles"].items():
        pool = [i for i in ids if lo <= max(x["dist"] for x in cand_tiles[i]["objects"]) < hi and i not in chosen]
        got = []
        for k in np.random.default_rng([SELECT["seed"], lo]).permutation(len(pool)):   # one tile per object, small files
            names = {x["name"] for x in cand_tiles[pool[k]]["objects"]}
            if len(got) < n and not names <= {x["name"] for i in chosen + got for x in cand_tiles[i]["objects"]}:
                box = tiles.tile(*cand_tiles[pool[k]]["tile"])["box"]
                cnt = int(catalog.tap(f"SELECT COUNT(*) AS n FROM nsc_dr2.object WHERE {catalog._box_where(*box)} AND deltamjd < 0.6")[0]["n"])
                if cnt <= SELECT["max_orphans"]:
                    got.append(pool[k])
                else:
                    print(f"  skip tile {pool[k]}: {cnt} single-night objects (deep field)")
        chosen += got
        print(f"tiles with a linkable known object at {lo}-{hi} AU (|b| >= {SELECT['min_abs_b']}): {len(pool)}, picked {min(n, len(pool))}")
    # orbit objects: many deep nights over several seasons, stratified by distance
    orb = []
    for (lo, hi) in SELECT["orbit_bins"]:
        pool = []
        for j, o in enumerate(objs):
            ks = per_obj[j]
            if len(ks) >= SELECT["min_nights"] and lo <= o["el"][0] < hi and np.median(V[j, ks]) < SELECT["vmax"] \
                    and len(seasons(nmjd[ks])) >= SELECT["min_seasons"]:
                pool.append(o["name"])
        pool.sort()
        orb += [pool[k] for k in np.random.default_rng([SELECT["seed"], lo]).permutation(len(pool))[:SELECT["orbit_per_bin"]]]
        print(f"orbit objects with a {lo}-{hi} AU: {len(pool)} candidates, picked {min(SELECT['orbit_per_bin'], len(pool))}")
    for name in SELECT["always"]:
        full = next(o["name"] for o in objs if o["pdes"] == name or name in o["name"])
        if full not in orb:
            orb.append(full)
    by = {o["name"]: o for o in objs}
    man = dict(selected=time.strftime("%Y-%m-%d"), rules={k: (str(v) if isinstance(v, dict) else v) for k, v in SELECT.items()},
               tiles=[dict(id=i, **cand_tiles[i]) for i in chosen],
               orbit_objects=[dict(name=n, pdes=by[n]["pdes"]) for n in orb],
               precovery_objects=[dict(name=n, pdes=by[n]["pdes"]) for n in orb if any(x in n for x in SELECT["always"])],
               dynamics=dict(trojans=["2005 TN53", "2001 QR322", "2006 RJ103"], plutinos=["134340", "90482", "28978"]))
    FIX.mkdir(parents=True, exist_ok=True)
    save("manifest.json", man)
    print(f"manifest: {len(chosen)} tiles, {len(orb)} orbit objects -> {FIX / 'manifest.json'}")


# ---------------------------------------------------------------- --refresh
class use_cache:
    """Point ORBITSIFT_CACHE at a directory for a block (fixture downloads vs the scratch network cache)."""
    def __init__(self, d):
        self.d = str(d)

    def __enter__(self):
        self.old = os.environ["ORBITSIFT_CACHE"]
        os.environ["ORBITSIFT_CACHE"] = self.d

    def __exit__(self, *a):
        os.environ["ORBITSIFT_CACHE"] = self.old


def mids(rows, ex):
    """Mid-exposure UTC MJD and filter of NSC single-night objects (as vet.mid_times does for link detections)."""
    return vet.mid_times([[0, 0, float(r["mjd"]), 0] for r in rows], ex)


def truth_in_rows(cands, rows, ex):
    """For SBDB candidates [(name, pdes)], the single-night objects (rows) within MATCH" of JPL Horizons.
    -> {name: dict(pdes, dets=[dict(id, mjd, mid, filt, ra, dec, hra, hdec, dist)])}."""
    mjd = np.array([float(r["mjd"]) for r in rows])
    ra, dec = (np.array([float(r[k]) for r in rows]) for k in ("ra", "dec"))
    nts = catalog.night(mjd)
    un = np.unique(nts)
    nm = np.array([mjd[nts == n].mean() for n in un])
    out = {}
    for name, pdes, *only in cands:
        use = np.isin(un, list(only[0])) if only else np.ones(len(un), bool)
        try:
            H = hz(pdes, nm[use])
        except net.ServiceError as e:
            print(f"  {name}: Horizons failed ({str(e)[:80]})")
            continue
        near = []
        for n, (hra, hdec) in zip(un[use], H[:, :2]):
            k = np.flatnonzero(nts == n)
            dx, dy = sep(ra[k], dec[k], hra, hdec)
            near += k[np.hypot(dx, dy) < 120].tolist()
        if not near:
            continue
        mt = mids([rows[k] for k in near], ex)
        H2 = hz(pdes, [m for m, _, _ in mt])
        dets = []
        for k, (m, f, _), h in zip(near, mt, H2):
            dx, dy = sep(ra[k], dec[k], h[0], h[1])
            if np.hypot(dx, dy) < MATCH:
                dets.append(dict(id=rows[k]["id"], mjd=float(mjd[k]), mid=float(m), filt=f, ra=float(ra[k]), dec=float(dec[k]),
                                 hra=float(h[0]), hdec=float(h[1]), dist=float(h[2]), V=float(h[3])))
        if dets:
            out[name] = dict(pdes=pdes, dets=dets)
    return out


def candidates(objs, box, mjd, pad=0.3):
    """SBDB objects whose two-body position is inside box (+pad deg) at any of the MJDs -> [(name, pdes, nights)]."""
    RA, DE, _, _ = two_body(objs, np.asarray(mjd, float))
    c = np.cos(np.radians((box[2] + box[3]) / 2))
    a0, a1 = box[0] - pad / c, box[1] + pad / c
    inr = ((RA - a0) % 360 <= (a1 - a0)) & (DE >= box[2] - pad) & (DE <= box[3] + pad)
    nts = catalog.night(mjd)
    return [(objs[k]["name"], objs[k]["pdes"], set(nts[inr[k]].tolist())) for k in np.flatnonzero(inr.any(1))]


def arcs(dets):
    """Sub-arcs of an object's archival detections (time-sorted): 'link' (first <= dtmax-day window with >= 4
    nights, what a link gives), 'season' (that whole season), '2 seasons', 'all' -> {kind: indices}."""
    mid = np.array([d["mid"] for d in dets])
    nts = catalog.night(mid)
    S = seasons(mid)
    out = {}
    for j, s in enumerate(S):
        s = s[np.argsort(mid[s])]
        if len(np.unique(nts[s])) < 4:
            continue
        for k in range(len(s)):
            w = s[(mid[s] >= mid[s[k]]) & (mid[s] <= mid[s[k]] + LINK["dtmax"])]
            if len(np.unique(nts[w])) >= 4:
                out["link"] = w
                break
        out["season"] = s
        if j + 1 < len(S):
            out["2 seasons"] = np.sort(np.r_[s, S[j + 1]])
        break
    if len(S) > 2 or ("2 seasons" not in out and len(S) == 2):
        out["all"] = np.argsort(mid)
    return out


def make_arc(dets, ix):
    return orbit.Arc([dets[k]["mid"] for k in ix], [dets[k]["ra"] for k in ix], [dets[k]["dec"] for k in ix],
                     config.DEFAULTS["orbit"]["sigma"], "W84")


def archive_dets(pdes, objs, ex, vl):
    """All NSC DR2 single-night objects of a known object: JPL positions on the DECam nights that cover it,
    small TAP boxes there, then a MATCH" cut on JPL positions at the mid-exposure times."""
    o = next(x for x in objs if x["pdes"] == pdes)
    nt = catalog.night(ex["mjd"])
    un, inv = np.unique(nt, return_inverse=True)
    nm = np.array([ex["mjd"][inv == k].mean() for k in range(len(un))])
    RA, DE, _, V = two_body([o], nm)
    U = orbit.unit(ex["ra"], ex["dec"])
    on = [k for k in range(len(un)) if ((orbit.unit(RA[0, k], DE[0, k]) @ U[inv == k].T > np.cos(np.radians(1.1)))
                                        & (vl[inv == k] > V[0, k] - 1.0)).any()]
    if not on:
        return []
    H = hz(pdes, nm[on])
    rows = []
    for c in range(0, len(on), 25):
        cl = [f"(o.ra BETWEEN {h[0] - 0.012 / np.cos(np.radians(h[1]))} AND {h[0] + 0.012 / np.cos(np.radians(h[1]))} AND "
              f"o.dec BETWEEN {h[1] - 0.012} AND {h[1] + 0.012} AND o.mjd BETWEEN {nm[k] - 0.6} AND {nm[k] + 0.6})"
              for k, h in zip(on[c:c + 25], H[c:c + 25])]
        rows += catalog.tap("SELECT o.id, o.ra, o.dec, o.mjd, o.deltamjd, o.ndet, o.gmag, o.rmag, o.imag, o.zmag, o.ymag, o.vrmag, "
                            "o.fwhm, o.flags FROM nsc_dr2.object AS o WHERE o.deltamjd < 0.6 AND (" + " OR ".join(cl) + ")")
    rows = list({r["id"]: r for r in rows}.values())
    if not rows:
        return []
    mt = mids(rows, ex)
    H2 = hz(pdes, [m for m, _, _ in mt])
    dets = []
    for r, (m, f, _), h in zip(rows, mt, H2):
        dx, dy = sep(float(r["ra"]), float(r["dec"]), h[0], h[1])
        if np.hypot(dx, dy) < MATCH:
            dets.append(dict(id=r["id"], mjd=float(r["mjd"]), mid=float(m), filt=f, ra=float(r["ra"]), dec=float(r["dec"]),
                             mag={b: float(r[c]) for b, c in catalog.MAG_COLUMNS.items() if r[c] and float(r[c]) < 50},
                             fwhm=float(r["fwhm"]), ndet=int(float(r["ndet"])), hra=float(h[0]), hdec=float(h[1]),
                             dist=float(h[2]), V=float(h[3])))
    return sorted(dets, key=lambda d: d["mid"])


PRECOVERY_TILES = 8


def precovery_start(name, truth):
    """Start of a precovery test: (arc, samples, mags, cache root). 2014 QX441: the benchmark's 5-night 2018 arc and
    tiles; other objects: their first link-like arc in the truth file, 1000 samples, tiles in fixtures/validation/precovery."""
    if "QX441" in name:
        a = json.loads((HERE / "fixtures" / "qx441_arc.json").read_text())
        return (orbit.Arc(a["mjd"], a["ra"], a["dec"], a["sigma"], a["site"]), np.load(HERE / "fixtures" / "qx441_samples.npy"),
                a["mags"], BENCH_CACHE)
    dets = truth["objects"][name]["dets"]
    ix = arcs(dets)["link"]
    arc = make_arc(dets, ix)
    S = orbit.sample(arc, orbit.fit(arc), 1000)
    by = {}
    for k in ix:
        for b, m in dets[k]["mag"].items():
            by.setdefault(b, []).append(m)
    return arc, S, {b: float(np.median(m)) for b, m in by.items()}, FIX / "precovery"


def refresh(net_cache, only=None):
    man = load("manifest.json")
    with use_cache(net_cache):
        objs = sbdb()
        ex = all_exposures()
    vl = catalog.vlimit(ex)
    truth = load("truth.json") if only and (FIX / "truth.json").exists() else {}
    truth.update(refreshed=time.strftime("%Y-%m-%d"))
    if only in (None, "tiles"):
        truth["tiles"] = {}                         # NSC DR2 is a frozen release: cached tiles are kept
        used = set()
        for t in man["tiles"]:
            T = tiles.tile(*t["tile"])
            used |= {f"{catalog.orphans_name(T['box'])}.csv.gz", f"{catalog.exposures_name(T['box'])}.csv.gz"}
            bench = (BENCH_CACHE / "nsc" / f"{catalog.orphans_name(T['box'])}.csv.gz").exists()   # the quickstart tile
            with use_cache(BENCH_CACHE if bench else FIX / "tiles"):
                rows, tex = catalog.orphans(T["box"]), catalog.exposures(T["box"])
            mjd = np.unique(catalog.night([float(r["mjd"]) for r in rows])) + 0.75
            c = candidates(objs, T["box"], mjd)
            truth["tiles"][T["id"]] = truth_in_rows(c, rows, tex)
            print(f"tile {T['id']}: {len(rows)} single-night objects, {len(c)} SBDB candidates, "
                  f"{len(truth['tiles'][T['id']])} known objects in the catalogue", flush=True)
        for f in (FIX / "tiles" / "nsc").glob("*"):
            if f.name not in used:
                f.unlink()
    if only in (None, "objects"):
        truth["objects"] = {}
        for o in man["orbit_objects"]:
            with use_cache(net_cache):
                dets = archive_dets(o["pdes"], objs, ex, vl)
            A = arcs(dets) if dets else {}
            t0 = {k: float(make_arc(dets, ix).t0) for k, ix in A.items()}
            el = horizons_elements(hz_target(o["pdes"]), list(t0.values())) if t0 else []
            truth["objects"][o["name"]] = dict(pdes=o["pdes"], dets=dets, elements=dict(zip(t0, el)))
            span = {k: np.ptp([dets[i]["mid"] for i in ix]) for k, ix in A.items()}
            print(f"{o['name']}: {len(dets)} NSC detections on {len(np.unique(catalog.night([d['mid'] for d in dets])))} nights, "
                  f"arcs (days) {span}", flush=True)
    if only in (None, "precovery"):
        truth["precovery"] = {}
        for o in man["precovery_objects"]:
            arc, S, mags, root = precovery_start(o["name"], truth)
            with use_cache(root):
                P = precovery.plan(arc, S, mags)
                rows = []
                for t, _ in P["todo"][:PRECOVERY_TILES]:
                    rows += catalog.orphans(t["box"])
            rows = list({r["id"]: r for r in rows}.values())
            truth["precovery"][o["name"]] = truth_in_rows([(o["name"], o["pdes"])], rows, ex).get(o["name"])
            print(f"precovery {o['name']}: {len(rows)} single-night objects in {min(len(P['todo']), PRECOVERY_TILES)} tiles, "
                  f"{len((truth['precovery'][o['name']] or {}).get('dets', []))} of them the object", flush=True)
        for f in list(BENCH_CACHE.rglob("*.npz")) + list(FIX.rglob("*.npz")):
            f.unlink()
    truth["dynamics"] = {}
    for p in man["dynamics"]["plutinos"]:
        r = next(x for x in objs if x["pdes"] == p)
        truth["dynamics"][r["name"]] = dict(pdes=p, el=r["el"][:7])
    save("truth.json", truth)
    print(f"fixtures: {sum(f.stat().st_size for f in FIX.rglob('*') if f.is_file()) / 1e6:.1f} MB in {FIX}")


# ---------------------------------------------------------------- metrics (offline)
def run_tile(T):
    """What `orbitsift run` does on a tile, minus the network-only static veto: link, keep core links, vet."""
    box = T["box"]
    d = catalog.detections(catalog.orphans(box))
    links = link.link_detections(d, (box[0] + box[1]) / 2, (box[2] + box[3]) / 2, "W84", **LINK)
    doc = dict(tile=T, box=box, site="W84", params=LINK, links=[l for l in links if tiles.in_core(T, l["ra"], l["dec"])])
    vet.vet(doc, "W84", static=False, **VET)
    return d, doc


def vetoes(l):
    v, out = l["vet"], []
    for w in ("miss", "crtrail", "intra", "kepler"):
        if v.get(f"veto_{w}"):
            out.append(f"miss (found on {v['miss']['found_nights']} of {v['miss']['exp_nights']} expected nights)" if w == "miss"
                       else f"kepler (rms {v['kepler']['rms']:.2f}\")" if w == "kepler" else w)
    return out


def rotate_orphans(T, seed):
    """Control: every night's single-night objects rotated about the tile centre by a random angle (one per
    night), written over the cached tile. Real movers no longer line up; everything else (density, nights,
    exposures, intra-night structure) stays."""
    import csv
    import gzip
    rows = catalog.orphans(T["box"])
    rng = np.random.default_rng(seed)
    c = orbit.unit((T["box"][0] + T["box"][1]) / 2, (T["box"][2] + T["box"][3]) / 2)
    nts = catalog.night([float(r["mjd"]) for r in rows])
    ang = {n: rng.uniform(0, 2 * np.pi) for n in np.unique(nts)}
    out = []
    for r, n in zip(rows, nts):
        v = orbit.unit(float(r["ra"]), float(r["dec"]))
        f = ang[n]
        w = v * np.cos(f) + np.cross(c, v) * np.sin(f) + c * (c @ v) * (1 - np.cos(f))
        out.append(dict(r, ra=repr(float(np.degrees(np.arctan2(w[1], w[0])) % 360)), dec=repr(float(np.degrees(np.arcsin(w[2]))))))
    path = catalog.cache_path(catalog.orphans_name(T["box"]))
    with gzip.open(path, "wt", newline="") as fh:
        wr = csv.DictWriter(fh, list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(out)


def recall(tile_ids, truth, n_controls):
    R = dict(objects=[], tiles=[], controls=[])
    fresh_cache(FIX / "tiles", BENCH_CACHE)
    for tid in tile_ids:
        T = tiles.tile(int(tid[:3]) + 0.5, int(tid[3:]) + 0.5)
        rows = {r["id"]: r for r in catalog.orphans(T["box"])}
        d, doc = run_tile(T)
        kept = set(d["id"].tolist())
        matched = set()
        for name, o in truth["tiles"][tid].items():
            dets = o["dets"]
            ids = {x["id"] for x in dets}
            mra, mdec = np.mean([x["hra"] for x in dets]), np.mean([x["hdec"] for x in dets])
            nts = catalog.night([x["mid"] for x in dets])
            if not tiles.in_core(T, mra, mdec):
                continue
            row = dict(name=name, tile=tid, nights=int(len(np.unique(nts))), dist=float(np.median([x["dist"] for x in dets])),
                       V=float(np.median([x["V"] for x in dets])), linkable=linkable(nts))
            if not row["linkable"]:
                row["status"] = "not linkable (catalogue nights)"
                R["objects"].append(row)
                continue
            after = [n for x, n in zip(dets, nts) if x["id"] in kept]
            best = None
            for k, l in enumerate(doc["links"]):
                m = ids & set(l["ids"])
                if len(set(catalog.night([x[2] for x, i in zip(l["det"], l["ids"]) if i in ids]))) >= 4 and len(m) >= len(l["ids"]) / 2:
                    best = best or l
                    matched.add(k)
            row["nights_after_cuts"] = int(len(np.unique(after)))
            if best is not None:
                row["linked"] = True
                row["survives"] = bool(best["vet"]["survives"])
                row["link_nights"], row["link_rms"] = best["nights"], best["rms"]
                row["foreign"] = len(set(best["ids"]) - ids)                  # detections in the link that are not the object
                row["vetoes"] = [w for w in ("miss", "crtrail", "intra", "kepler") if best["vet"].get(f"veto_{w}")]
                row["status"] = "found, survives vetoes" if row["survives"] else "linked, vetoed: " + ", ".join(vetoes(best))
                if row["foreign"]:
                    row["status"] += f"; the link holds {row['foreign']} detection(s) that are not the object"
            else:
                row["linked"] = row["survives"] = False
                if not linkable(after):
                    st = sum(1 for x in dets if x["id"] in rows and (rows[x["id"]]["gaia"] or rows[x["id"]]["ls"]))
                    row["status"] = (f"lost to catalogue cuts ({len(dets) - len([x for x in dets if x['id'] in kept])} of {len(dets)} "
                                     f"detections removed, {st} by a Gaia/Legacy Survey counterpart)")
                else:
                    row["status"] = "not linked"
            R["objects"].append(row)
        core = tiles.area([T["ra0"], T["ra1"], T["dec0"], T["dec1"]])
        un = [l for k, l in enumerate(doc["links"]) if k not in matched]
        R["tiles"].append(dict(tile=tid, area=core, links=len(doc["links"]), known_links=len(matched), unmatched=len(un),
                               unmatched_survivors=sum(l["vet"]["survives"] for l in un),
                               unmatched_survivors_5=sum(l["vet"]["survives"] and l["nights"] >= 5 for l in un)))
        path = catalog.cache_path(catalog.orphans_name(T["box"]))
        orig = path.read_bytes()
        for s in range(n_controls):
            rotate_orphans(T, 1000 * s + int(tid[:3]) * 100 + int(tid[3:]) + 50)
            _, cd = run_tile(T)
            path.write_bytes(orig)
            sv = [l for l in cd["links"] if l["vet"]["survives"]]
            R["controls"].append(dict(tile=tid, seed=s, area=core, links=len(cd["links"]), survivors=len(sv),
                                      survivors_5=sum(l["nights"] >= 5 for l in sv),
                                      links_5=sum(l["nights"] >= 5 for l in cd["links"])))
    return R


def ecl_helio(S, t0):
    """Heliocentric ecliptic osculating a, e, i of states (n, 6) (barycentric equatorial) at t0."""
    H = orbit.convert(S, t0, orbit.ECLIPTIC, orbit.HELIOCENTRIC)
    E = [orbit.elements(s[:3], s[3:], orbit.GM_SUN, orbit.ECLIPTIC, orbit.HELIOCENTRIC) for s in H]
    return np.array([[e["a"], e["e"], e["i"]] for e in E])


def quantile_of(x, samples):
    return float(np.mean(np.asarray(samples) < x))


def orbits(names, truth, kinds=("link", "season", "2 seasons", "all"), n=400):
    out = []
    for name in names:
        o = truth["objects"][name]
        dets = o["dets"]
        if not dets:
            out.append(dict(name=name, kind="-", status="no NSC detections"))
            continue
        A = arcs(dets)
        if not A:
            out.append(dict(name=name, kind="-", nights=int(len(np.unique(catalog.night([d["mid"] for d in dets])))),
                            status="too few NSC DR2 nights for an arc"))
        for kind in kinds:
            if kind not in A:
                continue
            ix = A[kind]
            arc = make_arc(dets, ix)
            row = dict(name=name, kind=kind, days=arc.days, n=len(ix), nights=int(len(np.unique(catalog.night(arc.mjd)))))
            fit = orbit.fit(arc, config.DEFAULTS["orbit"]["r_min"], config.DEFAULTS["orbit"]["r_max"])
            tr = o["elements"][kind]
            if fit is None:
                out.append(dict(row, status="no bound orbit"))
                continue
            S = orbit.sample(arc, fit, n)
            E = ecl_helio(S, fit.t0)
            best = E[0]
            row.update(rms=fit.rms, method="ranging" if arc.days < 300 else "linear", n_samples=len(S), status="ok")
            for j, k in enumerate("aei"):
                row[k], row[f"{k}_jpl"] = float(best[j]), tr[k]
                row[f"d{k}"] = float(best[j] - tr[k])
                lo, hi = np.percentile(E[:, j], [15.87, 84.13])
                row[f"s{k}"] = float((hi - lo) / 2)                  # 68% half-width (ranging clouds are not Gaussian)
                row[f"q{k}"] = quantile_of(tr[k], E[:, j])
            # calibration on the sky: the next JPL position after the arc (first detection of a later season)
            later = [d for d in dets if d["mid"] > arc.mjd.max() + 120]
            if later and kind != "all":
                d = later[0]
                RA, DE = orbit.predict(S, fit.t0, [d["mid"]])
                dx, dy = sep(RA[:, 0], DE[:, 0], RA[0, 0], DE[0, 0])
                C = np.cov(dx, dy)
                tx, ty = sep(d["hra"], d["hdec"], RA[0, 0], DE[0, 0])
                Ci = np.linalg.pinv(C)
                m2 = np.einsum("ni,ij,nj->n", np.c_[dx, dy], Ci, np.c_[dx, dy])
                t2 = float(np.r_[tx, ty] @ Ci @ np.r_[tx, ty])
                row.update(pred_dt=d["mid"] - arc.mjd.max(), pred_err=float(np.hypot(tx, ty)),
                           pred_ext=orbit.extent(RA[:, 0], DE[:, 0])[0], pred_q=quantile_of(t2, m2))
            out.append(row)
    return out


def astrometry(truth):
    rows = []
    groups = [(n, o["dets"]) for o2 in truth["tiles"].values() for n, o in o2.items()] + \
             [(n, o["dets"]) for n, o in truth["objects"].items()]
    by, seen = {}, set()
    for name, dets in groups:
        by.setdefault(name, []).extend(x for x in dets if x["id"] not in seen)
        seen |= {x["id"] for x in dets}
    for name, dets in by.items():
        dx, dy = sep([x["ra"] for x in dets], [x["dec"] for x in dets], np.array([x["hra"] for x in dets]),
                     np.array([x["hdec"] for x in dets]))
        rows.append(dict(name=name, n=len(dets), rms=float(np.sqrt(np.mean(np.r_[dx, dy] ** 2))), bias_ra=float(np.mean(dx)),
                         bias_dec=float(np.mean(dy)), max=float(np.max(np.hypot(dx, dy)))))
    return rows


def precover_metric(names, truth):
    out = []
    for name in names:
        tr = truth["precovery"].get(name)
        arc, S, mags, root = precovery_start(name, truth)
        fresh_cache(root)
        R = precovery.search(arc, S, mags, max_tiles=PRECOVERY_TILES, log=lambda *a: None)
        arc_n = set(catalog.night(arc.mjd).tolist())
        tdets = [x for x in (tr or {}).get("dets", []) if int(catalog.night(x["mid"])) not in arc_n]
        tid = {x["id"] for x in tdets}
        true_n = set(catalog.night([x["mid"] for x in tdets]).tolist())
        best = R["candidates"][0] if R["candidates"] else None
        pts = best["points"] if best else []
        good = [p for p in pts if p["id"] in tid]
        other = [c for c in R["candidates"][1:] if c["n"] >= 2 and not ({p["id"] for p in c["points"]} & tid)]
        out.append(dict(name=name, arc_days=arc.days, arc_nights=len(arc_n), true_nights=len(true_n), searched=R["n_exposures"],
                        found_nights=len(set(catalog.night([p["mid"] for p in good]).tolist())), found=len(good),
                        false=len(pts) - len(good), best_n=best["n"] if best else 0, best_rms=best["rms"] if best else None,
                        other_groups=len(other)))
    return out


def peri_long(x, v, mu=dynamics.GMP[0]):
    """Longitude of perihelion [deg] of (k, 3) ecliptic heliocentric states."""
    h = np.cross(x, v)
    ev = np.cross(v, h) / mu - x / np.linalg.norm(x, axis=1)[:, None]
    return np.degrees(np.arctan2(ev[:, 1], ev[:, 0])) % 360


LIT_TROJANS = {"2005 TN53": (58, 8), "2001 QR322": (66, 25), "2006 RJ103": (59, 7)}   # Lykawka et al. 2011 (arXiv:1011.1072), centre, amplitude
LIT_PLUTINOS = {"134340": "centre 180, amplitude 82 (arXiv:astro-ph/9904424)", "90482": "3:2 resonant (centre 180)",
                "28978": "3:2 resonant (centre 180)"}


def dynamics_metric(truth, kyr=100.0):
    import importlib.util
    spec = importlib.util.spec_from_file_location("trojan_libration", HERE.parent / "examples" / "trojan_libration.py")
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    out = []
    for name, el in ex.TROJANS.items():
        R = dynamics.libration(ex.EPOCH, dynamics.clones(orbit.state_from_elements(*el, ex.EPOCH), 20), kyr=kyr)
        s = R["summary"]
        out.append(dict(name=name, kind="Neptune Trojan (1:1)", n=s["n"], librating=s["frac_L4"], centre=s["centre_median"],
                        amp=s["amp_median"], lit=LIT_TROJANS[name]))
    for name, o in truth["dynamics"].items():
        el = o["el"]
        I = dynamics.integrate(el[6], dynamics.clones(orbit.state_from_elements(*el[:6], el[6]), 20), kyr * 1000)
        xs, vs = I["x"] - I["x"][:, :1], I["v"] - I["v"][:, :1]
        _, _, lN = dynamics.mean_longitude(xs[:, 4], vs[:, 4])
        cen, amp = [], []
        for j in range(xs.shape[1] - 5):
            _, _, lam = dynamics.mean_longitude(xs[:, 5 + j], vs[:, 5 + j])
            phi = (3 * lam - 2 * lN - peri_long(xs[:, 5 + j], vs[:, 5 + j])) % 360
            cen.append((phi.max() + phi.min()) / 2)
            amp.append((phi.max() - phi.min()) / 2)
        lib = np.array(amp) < 170
        out.append(dict(name=name, kind="plutino (3:2)", n=len(amp), librating=float(lib.mean()),
                        centre=float(np.median(np.array(cen)[lib])) if lib.any() else None,
                        amp=float(np.median(np.array(amp)[lib])) if lib.any() else None, lit=LIT_PLUTINOS[o["pdes"]]))
    return out


# ---------------------------------------------------------------- extend: a short arc grown with archival images
EXTEND = dict(name="(2015 BH518)", pdes="2015 BH518", arc=[57810, 57841], start="2009-01-01", end="2026-10-01",
              run=dict(names=["cadc", "noirlab", "eso", "listing"], samples=20000, ssois_clones=12, max_exposures=8, per_night=2,
                       max_iter=3))
EXT_CACHE = FIX / "extend"            # what the offline run reads: SSOIS answers, archive selections, cutouts, Gaia and LS DR10 stars
EXTEND_THRESHOLDS = dict(extend_nights=5, extend_false_nights=0, extend_da_rel=0.01)
FALSE_ARCSEC = 1.0                    # a point farther than this from JPL Horizons is not the object


def extend_start(truth):
    """The start: the object's NSC DR2 detections in a 27-day window of 2017 (4 nights) and its expected V."""
    dets = [d for d in truth["objects"][EXTEND["name"]]["dets"] if EXTEND["arc"][0] < d["mid"] < EXTEND["arc"][1]]
    mags = {}
    for d in dets:
        for b, m in d["mag"].items():
            mags.setdefault(b, []).append(m)
    return make_arc(dets, range(len(dets))), precovery.mag_in({b: float(np.median(m)) for b, m in mags.items()}, "r") + 0.3


def extend_run(truth):
    from orbitsift import extend, net
    from orbitsift.archives import noirlab
    arc, V = extend_start(truth)
    noirlab.LEGACY = not (EXT_CACHE / "extend" / "noirlab" / "pos").exists()    # a bundle cached before 15 Nov 2026
    old, net.OUTBOUND = net.OUTBOUND, "exact"       # a designated object; the fixtures hold the exact-position answers
    try:                                                # (an empty cache, as in --extend, has nothing old to read)
        return arc, extend.run(arc, V, EXTEND["start"], EXTEND["end"], allow_ssois=True, allow_cutouts=True, **EXTEND["run"])
    finally:
        noirlab.LEGACY = False
        net.OUTBOUND = old


def _key(p):
    return f"{p['origin']}|{p['mid']:.6f}"


def extend_refresh():
    """Network: run extend from the short arc in an empty cache, keep what it read as fixtures, and JPL Horizons
    positions at every measured point and elements at the orbit epochs (the truth)."""
    truth = load("truth.json")
    tmp = Path(tempfile.mkdtemp(prefix="orbitsift-val-ext-"))
    with use_cache(tmp):
        arc, R = extend_run(truth)
        pts = R["points"] + R["rejected"]
        pos = {}
        for site in {p["site"] for p in pts}:
            ps = [p for p in pts if p["site"] == site]
            for p, h in zip(ps, known.horizons(hz_target(EXTEND["pdes"]), [p["mid"] for p in ps], site)):
                pos[_key(p)] = [float(h[0]), float(h[1])]
        o0 = orbit.fit(arc)
        t0s = sorted({o0.t0, R["orbit"].t0})
        jpl = {f"{t:.6f}": e for t, e in zip(t0s, horizons_elements(hz_target(EXTEND["pdes"]), t0s))}
    shutil.rmtree(EXT_CACHE, ignore_errors=True)
    for sub in ("extend/cut", "extend/ssois", "extend/noirlab", "extend/cfht", "extend/eso", "nsc", "archive", "gaia"):
        # nsc: Gaia DR3 and LS DR10 stars; archive: NOIRLab HDU searches of the CCD lookup; gaia: stars per CCD
        if (tmp / sub).exists():
            shutil.copytree(tmp / sub, EXT_CACHE / sub)
    shutil.rmtree(tmp, ignore_errors=True)
    save("extend.json", dict(run=time.strftime("%Y-%m-%d"), config=EXTEND, jpl_elements=jpl, truth=pos))
    print(f"extend: {len(R['points'])} points, fixtures in {EXT_CACHE}")


def extend_metric(doc):
    """Offline: extend from the short arc on the fixtures, scored against JPL."""
    fresh_cache(EXT_CACHE)
    arc, R = extend_run(load("truth.json"))
    o, o0 = R["orbit"], orbit.fit(arc)
    T = doc["truth"]
    off = lambda p: float(np.hypot(*sep(p["ra"], p["dec"], *T[_key(p)])))
    pts = R["points"]
    false = {p["night"] for p in pts if off(p) > FALSE_ARCSEC}
    real_rej = [p for p in R["rejected"] if _key(p) in T and off(p) <= FALSE_ARCSEC]

    def da(orb):
        h, j = orbit.helio_elements(orb.x0, orb.v0, orb.t0), doc["jpl_elements"][f"{orb.t0:.6f}"]
        return h, j, abs(h["a"] - j["a"]) / j["a"]
    h, j, d = da(o)
    h0, j0, d0 = da(o0)
    return dict(nights=len({p["night"] for p in pts}), points=len(pts), false_nights=len(false), da_rel=d, da_rel_start=d0,
                a=h["a"], a_jpl=j["a"], e=h["e"], e_jpl=j["e"], i=h["i"], i_jpl=j["i"], a_start=h0["a"], a_start_jpl=j0["a"],
                rms=o.rms, days_start=arc.days, days=R["arc"].days, second_pass=f"{sum(s['ok'] for s in R['second_pass'])}/{len(R['second_pass'])}",
                offsets=[off(p) for p in pts], rejected=len(R["rejected"]), rejected_real=len(real_rej), listed=len(R["listed"]),
                iterations=R["iterations"], frames=R["frames"], run=doc["run"],
                by_archive={k: sum(p["inst"] == k for p in pts) for k in sorted({p["inst"] for p in pts})})


def extend_fails(m):
    N = dict(extend_nights=m["nights"], extend_false_nights=m["false_nights"], extend_da_rel=m["da_rel"])
    return [f"{k} = {f(N[k], '{:.4g}')} (threshold {t})" for k, t in EXTEND_THRESHOLDS.items()
            if (N[k] > t if k != "extend_nights" else N[k] < t)]


# ---------------------------------------------------------------- report
def f(x, fmt="{:.3f}"):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def summarize(R):
    """The headline numbers and the threshold checks -> (numbers, failures)."""
    N = {}
    lk = [o for o in R["recall"]["objects"] if o["linkable"]]
    N["linkable"] = len(lk)
    N["recall_linked"] = np.mean([o["linked"] for o in lk]) if lk else None
    N["recall_survives"] = np.mean([o["survives"] for o in lk]) if lk else None
    C = R["recall"]["controls"]
    area = sum(c["area"] for c in C)
    N["control_links_per_deg2"] = sum(c["links"] for c in C) / area if C else None
    N["control_survivors_per_deg2"] = sum(c["survivors"] for c in C) / area if C else None
    N["control_survivors5_per_deg2"] = sum(c["survivors_5"] for c in C) / area if C else None
    O = [o for o in R["orbits"] if o.get("status") == "ok"]
    lo = [o for o in O if o["kind"] == "all"]
    N["orbit_long_da_rel"] = float(np.median([abs(o["da"]) / o["a_jpl"] for o in lo])) if lo else None
    N["orbit_long_di_deg"] = float(np.median([abs(o["di"]) for o in lo])) if lo else None
    A = R["astrometry"]
    N["astrometry_rms"] = float(np.sqrt(np.sum([a["rms"] ** 2 * a["n"] for a in A]) / np.sum([a["n"] for a in A]))) if A else None
    P = [p for p in R["precovery"] if p["true_nights"]]
    N["precovery_found"] = float(np.mean([p["found_nights"] / p["true_nights"] for p in P])) if P else None
    q = [o[f"q{k}"] for o in O for k in "aei"]
    N["calib_1sigma"] = float(np.mean([0.1587 < x < 0.8413 for x in q])) if q else None
    N["calib_3sigma"] = float(np.mean([0.00135 < x < 0.99865 for x in q])) if q else None
    fails = extend_fails(R["extend"]) if R.get("extend") else []
    if R.get("extend"):
        N.update(extend_nights=R["extend"]["nights"], extend_false_nights=R["extend"]["false_nights"], extend_da_rel=R["extend"]["da_rel"])
    for k, t in THRESHOLDS.items():
        v = N.get(k)
        bad = v is None or (v > t if k.startswith(("control", "orbit", "astrometry")) else v < t)
        if bad:
            fails.append(f"{k} = {f(v)} (threshold {t})")
    return N, fails


def markdown(R, N, fails, truth):
    man = load("manifest.json")
    L = ["# Validation on known objects", "",
         "Generated by `python benchmarks/validate.py` (offline, from `benchmarks/fixtures/validation`); do not edit by hand. "
         f"Tiles and objects selected on {man['selected']} by `--select` from JPL SBDB predictions and the NSC DR2 exposure list "
         f"alone (rules in `SELECT`), before the linker ran on them; truth from JPL Horizons, refreshed {truth['refreshed']}. "
         "Everything below can be regenerated with `--refresh` (network) and then the offline run.", ""]
    lk = [o for o in R["recall"]["objects"] if o["linkable"]]
    C, T = R["recall"]["controls"], R["recall"]["tiles"]
    O = [o for o in R["orbits"] if o.get("status") == "ok"]
    L += ["## Summary", "", table(["metric", "value", "threshold (test)"], [
        ["blind linking recall (linked)", f"{sum(o['linked'] for o in lk)}/{len(lk)} = {f(N['recall_linked'], '{:.0%}')}", f"≥ {THRESHOLDS['recall_linked']:.0%}"],
        ["recall after the offline vetoes", f"{sum(o['survives'] for o in lk)}/{len(lk)} = {f(N['recall_survives'], '{:.0%}')}", f"≥ {THRESHOLDS['recall_survives']:.0%}"],
        ["control links surviving, per deg²", f"{f(N['control_survivors_per_deg2'], '{:.2f}')} (≥ 5 nights: {f(N['control_survivors5_per_deg2'], '{:.2f}')})",
         f"≤ {THRESHOLDS['control_survivors_per_deg2']}"],
        ["orbit, full archival arc: median abs(Δa)/a", f(N["orbit_long_da_rel"], "{:.2%}"), f"≤ {THRESHOLDS['orbit_long_da_rel']:.1%}"],
        ["orbit, full archival arc: median abs(Δi)", f(N["orbit_long_di_deg"], "{:.4f}°"), f"≤ {THRESHOLDS['orbit_long_di_deg']}°"],
        ["NSC DR2 astrometry vs JPL, rms per coordinate", f(N["astrometry_rms"], '{:.3f}"'), f"≤ {THRESHOLDS['astrometry_rms']}\""],
        ["precovery: true archival nights recovered", f(N["precovery_found"], "{:.0%}"), f"≥ {THRESHOLDS['precovery_found']:.0%}"],
        ["calibration: JPL a, e, i inside the 68% / 99.7% sample interval", f"{f(N['calib_1sigma'], '{:.0%}')} / {f(N['calib_3sigma'], '{:.0%}')}",
         f"99.7%: ≥ {THRESHOLDS['calib_3sigma']:.0%}"]] + ([
        ["extend from a 27-day arc: new nights (false)", f"{R['extend']['nights']} ({R['extend']['false_nights']})",
         f"≥ {EXTEND_THRESHOLDS['extend_nights']} (≤ {EXTEND_THRESHOLDS['extend_false_nights']} false)"],
        ["extend: abs(Δa)/a vs JPL, start arc → extended", f"{R['extend']['da_rel_start']:.1%} → {R['extend']['da_rel']:.2%}",
         f"≤ {EXTEND_THRESHOLDS['extend_da_rel']:.0%}"]] if R.get("extend") else [])), ""]
    L += [("**All thresholds met.**" if not fails else "**Below threshold:** " + "; ".join(fails)), ""]
    # 1 recall
    rec = R["recall"]["objects"]
    L += ["## 1. Blind linking recall", "",
          f"One-line: {sum(o['linked'] for o in lk)} of {len(lk)} linkable known objects linked blind "
          f"({sum(o['survives'] for o in lk)} also pass the vetoes) in {len(T)} tiles; distances "
          f"{f(min([o['dist'] for o in lk], default=None), '{:.0f}')}-{f(max([o['dist'] for o in lk], default=None), '{:.0f}')} AU.", "",
          "Linkable = at least 4 nights with an NSC DR2 single-night object within 2\" of the JPL Horizons position, 3 of them "
          "within 40 days (what the linker needs), counted before OrbitSift's catalogue cuts. Pipeline: `link` with the default "
          "settings, then `vet` without the static veto (a TAP query per detection, network only). Missed objects keep their reason.", "",
          table(["object", "tile", "dist (AU)", "V (JPL)", "nights", "after cuts", "result"],
                [[o["name"], o["tile"], f(o["dist"], "{:.1f}"), f(o["V"], "{:.1f}"), o["nights"], o.get("nights_after_cuts", "-"),
                  o["status"] + (f" ({o['link_nights']} nights, rms {o['link_rms']:.3f}\")" if o.get("linked") else "")]
                 for o in sorted(rec, key=lambda o: (not o["linkable"], o["dist"]))]), "",
          "Rows marked *not linkable* are known objects in the tiles with too few catalogue nights: not in the denominator, "
          "listed so the selection can be checked. An object near a tile edge can be tested in two neighbouring tiles "
          "(each tile sees its own part of the nights), as the survey does.", ""]
    vt = [o for o in lk if o.get("linked") and not o["survives"]]
    if vt:
        cnt = {w: sum(w in o["vetoes"] for o in vt) for w in ("miss", "crtrail", "intra", "kepler")}
        L += [f"**Where real objects are lost.** {len(vt)} of {sum(o['linked'] for o in lk)} linked known objects are vetoed: "
              + ", ".join(f"{w} {n}" for w, n in cnt.items() if n) + ". "
              f"Kepler vetoes: {sum('kepler' in o['vetoes'] and o['foreign'] > 0 for o in vt)} of {cnt['kepler']} are links that "
              "picked up foreign detections (the Kepler test has no outlier rejection, so one wrong point kills the real object). "
              "Missing-night vetoes: the object is absent from the catalogue on nights where a deep exposure covers its predicted "
              "position (chip gaps, depth estimates, detections merged with other sources), on more than 30% of them. "
              "Linking itself loses " + str(sum(not o["linked"] for o in lk)) + " (listed above).", ""]
    # 2 false positives
    area = sum(c["area"] for c in C)
    L += ["## 2. False positives", "",
          f"One-line: in {len(C)} rotated controls ({area:.1f} deg² in total) {sum(c['links'] for c in C)} links formed "
          f"({f(N['control_links_per_deg2'], '{:.1f}')} per deg²) and {sum(c['survivors'] for c in C)} survived the vetoes "
          f"({f(N['control_survivors_per_deg2'], '{:.2f}')} per deg², {sum(c['survivors_5'] for c in C)} with ≥ 5 nights).", "",
          "Control: every night's single-night objects rotated about the tile centre by its own random angle, so that no real "
          "mover lines up across nights while density, nights, exposures and each night's own structure stay; the same pipeline "
          "runs on it. Every surviving control link is false by construction. The real tiles' links that match no known object are "
          "counted too (they can be unknown objects or chance links; positions are not listed).", "",
          table(["tile", "deg²", "real: links / known / other / other surviving (≥5 n)", "controls: links (≥5 n) / surviving (≥5 n)"],
                [[t["tile"], f(t["area"], "{:.2f}"), f"{t['links']} / {t['known_links']} / {t['unmatched']} / "
                  f"{t['unmatched_survivors']} ({t['unmatched_survivors_5']})",
                  " ; ".join(f"{c['links']} ({c['links_5']}) / {c['survivors']} ({c['survivors_5']})" for c in C if c["tile"] == t["tile"])]
                 for t in T]), ""]
    # 3 orbits
    def orow(o):
        if o.get("status") != "ok":
            return [o["name"], o["kind"], f(o.get("days"), "{:.0f}"), o.get("nights", "-"), "-", o["status"], "", "", ""]
        return [o["name"], o["kind"], f(o["days"], "{:.0f}"), o["nights"], f(o["rms"], "{:.3f}"),
                f"{o['a']:.2f} / {o['a_jpl']:.2f} ({o['da']:+.2f} ± {o['sa']:.2f})", f"{o['e']:.3f} / {o['e_jpl']:.3f} ({o['de']:+.3f} ± {o['se']:.3f})",
                f"{o['i']:.3f} / {o['i_jpl']:.3f} ({o['di']:+.3f} ± {o['si']:.3f})", o["method"]]
    bins = [(0, 70), (70, 300), (300, 1100), (1100, 1e9)]
    brow = []
    for lo, hi in bins:
        g = [o for o in O if lo <= o["days"] < hi]
        bad = [o for o in R["orbits"] if o.get("status") not in ("ok", None) and o.get("days") is not None and lo <= o["days"] < hi]
        if g or bad:
            brow.append([f"{lo}-{hi if hi < 1e9 else '∞'} d", len(g) + len(bad),
                         f(np.median([abs(o["da"]) / o["a_jpl"] for o in g]) if g else None, "{:.2%}"),
                         f(max([abs(o["da"]) / o["a_jpl"] for o in g]) if g else None, "{:.1%}"),
                         f(np.median([abs(o["de"]) for o in g]) if g else None, "{:.4f}"),
                         f(np.median([abs(o["di"]) for o in g]) if g else None, "{:.4f}"),
                         f(np.median([o["sa"] / o["a_jpl"] for o in g]) if g else None, "{:.2%}"), len(bad)])
    L += ["## 3. Orbits from archival data alone", "",
          f"One-line: on {len({o['name'] for o in O if o['kind'] == 'all'})} objects with multi-year NSC DR2 arcs the full-arc "
          f"orbit gives median abs(Δa)/a {f(N['orbit_long_da_rel'], '{:.2%}')} and abs(Δi) {f(N['orbit_long_di_deg'], '{:.4f}')}°; "
          "arcs under 70 days do not constrain a and e (table by arc length).", "",
          "Input: only the NSC DR2 single-night objects of each object (matched to JPL within 2\"), at mid-exposure times, sigma "
          "0.15\". Sub-arcs: *link* (first ≤ 40-day window with ≥ 4 nights, what a link gives), *season*, *2 seasons*, *all*. "
          "OrbitSift's heliocentric osculating ecliptic elements at the arc epoch against JPL Horizons' at the same epoch; ± is the "
          "68% half-width of 400 orbit samples (ranging under 300 days, covariance above).", "",
          table(["arc length", "fits", "median abs(Δa)/a", "worst abs(Δa)/a", "median abs(Δe)", "median abs(Δi) (°)",
                 "median declared σa/a (68% half-width)", "no bound orbit"], brow), "",
          table(["object", "arc", "days", "nights", "rms (\")", "a OrbitSift / JPL (Δ ± σ)", "e", "i (°)", "samples"],
                [orow(o) for o in R["orbits"]]), ""]
    # 4 astrometry
    A = R["astrometry"]
    fr = load("forced.json") if (FIX / "forced.json").exists() else None
    L += ["## 4. Astrometry", "",
          f"One-line: NSC DR2 positions of {sum(a['n'] for a in A)} detections of {len(A)} known objects are "
          f"{f(N['astrometry_rms'], '{:.3f}')}\" rms per coordinate from JPL Horizons (median per object "
          f"{f(np.median([a['rms'] for a in A]) if A else None)}\", worst {f(max([a['rms'] for a in A], default=None))}\").", "",
          "These are the positions the linker and the orbit fits use. The match radius (2\") cuts the tail; JPL's own ephemeris "
          "uncertainty is included in the residuals.", "",
          table(["object", "detections", "rms (\")", "mean ΔRA cos δ (\")", "mean ΔDec (\")", "max (\")"],
                [[a["name"], a["n"], f(a["rms"]), f(a["bias_ra"], "{:+.3f}"), f(a["bias_dec"], "{:+.3f}"), f(a["max"])] for a in A]), ""]
    if fr:
        L += [f"**Forced measurements** on DECam CCDs (`--forced`, run {fr['run']}): {fr['summary']}", "",
              table(["object", "CCD", "filter", "S/N", "ΔRA cos δ (\")", "ΔDec (\")", "accepted"],
                    [[m["name"], m["file"], m["filt"], f(m["snr"], "{:.0f}"), f(m["dra"], "{:+.3f}"), f(m["ddec"], "{:+.3f}"),
                      "yes" if m.get("accepted") else "no"]
                     for m in fr["measurements"]]), ""]
    else:
        L += ["**Forced measurements:** not measured yet (`python benchmarks/validate.py --forced` downloads the CCDs).", ""]
    # 5 precovery
    P = R["precovery"]
    L += ["## 5. Precovery", "",
          f"One-line: from short arcs of {len(P)} known objects, precovery recovered "
          f"{sum(p['found_nights'] for p in P)} of {sum(p['true_nights'] for p in P)} true archival nights "
          f"with {sum(p['false'] for p in P)} false points added.", "",
          "`precover` (defaults, the 8 tiles with the most expected detections) from the start arc; truth = the object's NSC "
          "single-night objects in those tiles outside the arc's nights. *found* = points of the best candidate that are the object; "
          "*false* = its points that are not; *other groups* = other candidates with ≥ 2 points and no true point.", "",
          table(["object", "start arc (d / nights)", "searched exposures", "true nights", "found nights", "false points",
                 "best candidate (points, rms)", "other groups"],
                [[p["name"], f"{p['arc_days']:.0f} / {p['arc_nights']}", p["searched"], p["true_nights"], p["found_nights"], p["false"],
                  f"{p['best_n']}, {f(p['best_rms'])}\"", p["other_groups"]] for p in P]), ""]
    # 6 dynamics
    D = R.get("dynamics")
    L += ["## 6. Dynamics", ""]
    if D:
        L += [f"One-line: {sum(d['librating'] == 1 for d in D)} of {len(D)} known resonant objects librate in every clone over 100 kyr; "
              "centres and amplitudes against the literature below.", "",
              "Nominal JPL orbit + 20 clones (relative perturbation 1e-6, a chaos check, not the orbit uncertainty), Sun + 4 giant planets "
              "from DE440s, 100 kyr. Trojans: `dynamics.libration` (λ − λ_Neptune). Plutinos: φ = 3λ − 2λ_N − ϖ from the same integration. "
              "Centre = (max + min) / 2, amplitude = (max − min) / 2 over the run.", "",
              table(["object", "resonance", "librating clones", "centre (°)", "amplitude (°)", "literature"],
                    [[d["name"], d["kind"], f"{d['librating']:.0%} of {d['n']}", f(d["centre"], "{:.1f}"), f(d["amp"], "{:.1f}"),
                      (f"centre {d['lit'][0]}, amplitude {d['lit'][1]} (Lykawka et al. 2011)" if isinstance(d["lit"], tuple) else d["lit"])]
                     for d in D]), ""]
    else:
        L += ["Not run in this mode.", ""]
    # 7 calibration
    L += ["## 7. Calibration of the declared uncertainty", "",
          f"One-line: JPL's a, e, i fall inside OrbitSift's central 68% sample interval in {f(N['calib_1sigma'], '{:.0%}')} of "
          f"{3 * len(O)} cases (ideal 68%) and inside 99.7% in {f(N['calib_3sigma'], '{:.0%}')} (ideal 99.7%).", "",
          "Per fit and element: the fraction of orbit samples below the JPL value (q). Honest uncertainties give q uniform in 0-1. "
          "On the sky: the JPL position at the next season after the arc against the predicted sample cloud "
          "(q = fraction of samples closer in Mahalanobis distance; inside the 68% contour if q < 0.68).", ""]
    cal = []
    for kind in ("link", "season", "2 seasons", "all"):
        g = [o for o in O if o["kind"] == kind]
        if not g:
            continue
        q = [o[f"q{k}"] for o in g for k in "aei"]
        s = [o["pred_q"] for o in g if "pred_q" in o]
        cal.append([kind, len(g), f"{np.mean([0.1587 < x < 0.8413 for x in q]):.0%}", f"{np.mean([0.00135 < x < 0.99865 for x in q]):.0%}",
                    f"{np.mean([x < 0.683 for x in s]):.0%} / {np.mean([x < 0.997 for x in s]):.0%} of {len(s)}" if s else "-",
                    f(np.median([o['pred_err'] for o in g if 'pred_err' in o]) if s else None, '{:.1f}"'),
                    f(np.median([o['pred_ext'] for o in g if 'pred_ext' in o]) if s else None, '{:.1f}"')])
    L += [table(["arc", "fits", "a, e, i in 68%", "a, e, i in 99.7%", "next-season position in 68% / 99.7%",
                 "median miss", "median cloud 95% extent"], cal), ""]
    # distant hook
    L += ["## 8. Distant objects (r > 55 AU)", ""]
    if DISTANT.exists():
        dd = json.loads(DISTANT.read_text())
        L += [dd.get("summary", ""), "", table(dd["columns"], dd["rows"]) if dd.get("rows") else "", ""]
    else:
        L += ["Pending: measured separately (hook: `benchmarks/fixtures/validation/distant.json` with `summary`, `columns`, `rows`).", ""]
    E = R.get("extend")
    L += ["## 9. Extending a short arc (`extend`)", ""]
    if E:
        L += [f"One-line: from a {E['days_start']:.0f}-day NSC DR2 arc of the Centaur {EXTEND['name']} (4 nights), `extend` added {E['points']} points on "
              f"{E['nights']} new nights ({E['false_nights']} false) from {', '.join(f'{k} {n}' for k, n in E['by_archive'].items())}; "
              f"the arc grew to {E['days']:.0f} days and abs(Δa)/a against JPL went from {E['da_rel_start']:.1%} to {E['da_rel']:.2%}.", "",
              f"Start: its NSC DR2 detections between MJD {EXTEND['arc'][0]} and {EXTEND['arc'][1]} (truth.json). Run (`--extend`, "
              f"{E['run']}): {', '.join(f'{k}={v}' for k, v in EXTEND['run'].items())}, dates {EXTEND['start']} to {EXTEND['end']}; "
              "the offline run replays it from the fixtures (SSOIS answers, archive selections, RICE-compressed cutouts, Gaia and "
              f"Legacy Survey stars). False = a point more than {FALSE_ARCSEC:g}\" from JPL Horizons. Points rejected by the rules: "
              f"{E['rejected']} ({E['rejected_real']} of them within {FALSE_ARCSEC:g}\" of JPL, i.e. real but below the cuts); "
              f"exposures only listed (login archives): {E['listed']}; frames measured: {E['frames']}.", "",
              table(["", "a (AU)", "JPL a (AU)", "abs(Δa)/a", "e / JPL", "i (°) / JPL", "arc (d)", "rms (\")"],
                    [["start arc", f(E["a_start"], "{:.2f}"), f(E["a_start_jpl"], "{:.2f}"), f(E["da_rel_start"], "{:.1%}"), "", "",
                      f(E["days_start"], "{:.0f}"), ""],
                     ["after extend", f(E["a"], "{:.3f}"), f(E["a_jpl"], "{:.3f}"), f(E["da_rel"], "{:.3%}"),
                      f"{E['e']:.4f} / {E['e_jpl']:.4f}", f"{E['i']:.3f} / {E['i_jpl']:.3f}", f(E["days"], "{:.0f}"), f(E["rms"])]]), "",
              table(["iteration", "exposures stacked", "clones", "best clone S/N", "max of 96 controls", "threshold", "new nights"],
                    [[i["iteration"], i["exposures"], i["clones"], f((i["stack"] or {}).get("snr"), "{:.1f}"),
                      f((i["stack"] or {}).get("ctl_max"), "{:.1f}"), f((i["stack"] or {}).get("threshold"), "{:.1f}"), len(i["new_nights"])] for i in E["iterations"]]), "",
              f"Offsets of the accepted points from JPL: median {f(np.median(E['offsets']) if E['offsets'] else None)}\", "
              f"max {f(max(E['offsets'], default=None))}\". Second forced pass: {E['second_pass']} found again.", ""]
    else:
        L += ["Not run (`python benchmarks/validate.py --extend` makes the fixtures).", ""]
    L += ["## Limits", "",
          "- Small samples: the numbers above come from a handful of tiles and objects chosen to keep the fixtures small; "
          "treat percentages as estimates with wide binomial errors.",
          "- The static veto (a TAP query per detection) is not part of the offline run; in a real survey it removes more false links, "
          "so the false-positive rates above are upper limits for that step and recall may drop slightly.",
          "- Truth is JPL's orbit: objects with poor JPL orbits, or unknown ones, cannot be scored.",
          "- Tiles are restricted to |b| ≥ 20° (dense Galactic fields make far more chance links and are not measured here).", ""]
    L += ['## Checks on live data (not in this offline report)', '', '- Cross-tile linking (`link --blocks 3`): the L4 Neptune Trojan 2015 VU207 in tile 037-28 is linked on 7 nights by the tile and on 9 by the 3x3 block, all within 0.11" of JPL (`tests/test_network.py`, passed 10 Nov 2026).', '- Second sb_ident pass: 2014 QX441 at 0.08" from its NSC DR2 detection (`tests/test_network.py`, passed 10 Nov 2026).', '']
    return "\n".join(L)


def report(quick=False):
    man, truth = load("manifest.json"), load("truth.json")
    t0 = time.time()
    tiles_ = [t["id"] for t in man["tiles"]]
    objs = [o["name"] for o in man["orbit_objects"]]
    pre = [o["name"] for o in man["precovery_objects"]]
    if quick:
        tiles_, objs, pre = QUICK["tiles"], QUICK["objects"], QUICK["precovery"]
    R = dict(recall=recall(tiles_, truth, 1 if quick else 3))
    R["orbits"] = orbits(objs, truth, kinds=("link", "all") if quick else ("link", "season", "2 seasons", "all"))
    R["astrometry"] = astrometry(truth)
    R["precovery"] = precover_metric(pre, truth)
    if not quick:
        R["dynamics"] = dynamics_metric(truth)
        if (FIX / "extend.json").exists():
            R["extend"] = extend_metric(load("extend.json"))      # last: it replaces the cache
    N, fails = summarize(R)
    for k, v in N.items():
        print(f"{k:30s} {f(v, '{:.4g}')}")
    print("thresholds:", "all met" if not fails else "; ".join(fails), f"({time.time() - t0:.0f} s)")
    if not quick:
        DOC.write_text(markdown(R, N, fails, truth))
        print(f"wrote {DOC}")
    return R, N, fails


QUICK = dict(tiles=["018-08", "335-13"], objects=["667522 (2011 MV11)", "(2015 BH518)"], precovery=["523735 (2014 QX441)"])


def forced(net_cache, per_object=4, n_objects=4):
    """Forced measurements (images.measure) on the DECam CCDs of NSC detections of the brightest orbit objects,
    at the JPL position, against JPL at the CCD's mid-exposure time. CCDs go to a temporary directory and are deleted."""
    from orbitsift import images
    truth = load("truth.json")
    objs = sorted(truth["objects"].items(), key=lambda kv: np.median([d["V"] for d in kv[1]["dets"]]) if kv[1]["dets"] else 99)
    out, tmp = [], Path(tempfile.mkdtemp(prefix="orbitsift-val-ccd-"))
    with use_cache(net_cache):
        for name, o in objs[:n_objects]:
            dets = o["dets"]
            pick = [dets[s[len(s) // 2]] for s in seasons([d["mid"] for d in dets])][:per_object]
            for d in pick:
                recs = [r for r in images.archive_hdus(d["hra"], d["hdec"]) if r.get("ra_center") is not None
                        and abs(images.mjd_of(r["file_dateobs"]) - d["mjd"]) < 0.01
                        and abs(((d["hra"] - r["ra_center"] + 180) % 360 - 180) * np.cos(np.radians(d["hdec"]))) < images.CCD_HALF[0]
                        and abs(d["hdec"] - r["dec_center"]) < images.CCD_HALF[1]
                        and r.get("file_release_date", "9999")[:10] <= time.strftime("%Y-%m-%d")]
                if not recs:
                    print(f"  {name} {d['mid']:.3f}: no public CCD")
                    continue
                rec = sorted(recs, key=lambda r: "ls9" not in r["archive_filename"])[0]
                path = images.retrieve(rec, tmp)
                try:
                    def pred(mid):
                        h = hz(o["pdes"], [mid])[0]
                        return float(h[0]), float(h[1]), np.eye(2) * 0.5 ** 2
                    r, _ = images.measure(path, pred)
                finally:
                    path.unlink()
                if "ra" not in r:
                    print(f"  {name} {r['file']}: {r.get('err')}")
                    continue
                h = hz(o["pdes"], [r["mid"]])[0]
                dx, dy = sep(r["ra"], r["dec"], h[0], h[1])
                acc = bool(r.get("snr_fit", 0) >= config.DEFAULTS["forced"]["min_snr"] and r.get("dmah_psf", 99) <= 3
                           and images.point_like(r.get("snr_fit", 0), r.get("s_ratio", 0)) and r["stars"].get("n", 0) >= 3)      # = forced's default cuts
                out.append(dict(name=name, file=r["file"], filt=r["filt"], snr=r.get("snr_fit"), dra=float(dx), ddec=float(dy),
                                stars=r["stars"].get("n"), s_ratio=r.get("s_ratio"), dmah=r.get("dmah_psf"), accepted=acc))
                print(f"  {name} {r['file']} S/N {r.get('snr_fit', 0):.0f}: {dx:+.3f} {dy:+.3f}\"", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    ok = [m for m in out if m["accepted"]]
    rms = float(np.sqrt(np.mean([m["dra"] ** 2 + m["ddec"] ** 2 for m in ok]) / 2)) if ok else None
    save("forced.json", dict(run=time.strftime("%Y-%m-%d"), measurements=out,
                             summary=f"{len(ok)} of {len(out)} measurements pass `forced`'s default acceptance cuts (S/N >= 5, "
                                     f"inside the 3-sigma ellipse, PSF width, >= 3 stars) on {len({m['name'] for m in ok})} objects: "
                                     f"rms per coordinate {f(rms)}\" from JPL Horizons (worst offset "
                                     f"{f(max([np.hypot(m['dra'], m['ddec']) for m in ok], default=None))}\"). Rejected ones are listed too."))
    print(f"forced: {len(ok)} measurements, rms {f(rms)}\"")


def multiyear_recall(fix, kernel, work=None, threads=4):
    """The multi-year linker with the frozen rule A2 on the public fixture (two regions of the 2026 pilot strip, block 3):
    seeds (real and the shift controls 1-3), growth, then
    - recall: the DES objects among the frozen run's candidates (survey/candidates_z1.json) with >= 7 nights in the fixture's
      catalogue, each credited to a candidate holding more than half of its rows from the object's rows (PREREG rule), against
      the survey's own code on the same input (survey/growth_fixture.json);
    - controls: candidates of shift1-3 (the survey's: 0 / 0 / 0);
    - identity: every candidate equal to the survey's code's: rows, nights, chi2/nu and P_chance exactly, q to 1e-6 (the seeds
      made here start the fits from gamma, gamma-dot equal to the survey's seed tables to 1e-10, so q moves in the last digits).
    work: a folder to keep seeds and catalogues (existing seed tables are reused). -> dict; ok = all three hold."""
    from orbitsift import growth, multiyear
    fix = Path(fix)
    work = Path(work or tempfile.mkdtemp(prefix="orbitsift-my-"))
    regions = [tuple(b["ra"] + b["dec"]) for b in json.loads((fix / "MANIFEST.json").read_text())["region"]["boxes"]]
    ref = json.loads((fix / "survey" / "growth_fixture.json").read_text())
    pre = growth.preset("a2")["rule"]
    par = dict(pre["growth"], **{k: pre["final"][k] for k in growth.FINAL})
    earth = growth.earth_table(kernel)
    out, cat = {}, None
    for mode in ("real", "shift1", "shift2", "shift3"):
        dirs = []
        for k, reg in enumerate(regions):
            d = work / mode / f"r{k}"
            multiyear.run(fix / "rows", fix / "exposures.csv.gz", reg, d, origin=(0, -7), cat=mode == "real" and not (d / "catalogue.npz").exists(),
                          control=None if mode == "real" else mode, log=lambda *a: None)
            dirs.append(d)
        if cat is None:
            cat = multiyear.join_catalogues([dict(np.load(work / "real" / f"r{k}" / "catalogue.npz")) for k in range(len(regions))])
        r = growth.grow(cat, [t for _, t in multiyear.seed_tables(*dirs)], earth, par, None if mode == "real" else mode, threads)
        out[mode] = {" ".join(map(str, sorted(c["ids"]))): [c["nights"], c["chi2nu"], c["pch"], c["q"]] for c in r["cands"]}
        print(f"{mode}: {r['nseeds']} seeds, {r['nraw']} sets, {len(r['cands'])} candidates", flush=True)
    Z = json.loads((fix / "survey" / "candidates_z1.json").read_text())["candidates"]
    keys = set(cat["key"].tolist())
    objs = []
    for k, z in enumerate(Z):
        inside = [d for i, d in zip(z["ids"], z["det"]) if i in keys]
        if z["status"].startswith("DES object") and len(np.unique(np.floor(np.array([d[2] for d in inside]) - 0.5))) >= 7:
            objs.append(k)

    def credited(cands):
        got = set()
        for c in cands:
            ids = [int(i) for i in c.split()]
            for k in objs:
                if sum(i in set(Z[k]["ids"]) for i in ids) > 0.5 * len(ids):
                    got.add(k)
        return got
    mine, theirs = credited(out["real"]), credited(ref["real"]["cands"])
    print(f"recall on the fixture: {len(mine)} of {len(objs)} DES objects with >= 7 nights in it; the survey's code: {len(theirs)} "
          f"({'same list' if mine == theirs else 'DIFFERENT lists'})")
    for k in objs:
        name = Z[k]["status"].split("(")[0].replace("DES object", "").strip() or "(held-out half)"
        print(f"  candidate {k:2d} {name:16s} nights {Z[k]['nights']:2d} in the strip run | recovered: port {'yes' if k in mine else 'no '} survey {'yes' if k in theirs else 'no'}")
    ctrl = [len(out[m]) for m in ("shift1", "shift2", "shift3")]
    same = all(out[m].keys() == ref[m]["cands"].keys() and all(out[m][c][:3] == ref[m]["cands"][c][:3]
               and np.allclose(out[m][c][3], ref[m]["cands"][c][3], rtol=1e-6, atol=1e-12) for c in out[m]) for m in out)
    print(f"controls shift1-3: {ctrl[0]} / {ctrl[1]} / {ctrl[2]} candidates; every candidate equal to the survey's code's: {same}")
    return dict(objects=objs, recovered=sorted(mine), survey=sorted(theirs), controls=ctrl, identical=same,
                ok=mine == theirs and ctrl == [0, 0, 0] and same)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="minimal subset; check the thresholds, write nothing")
    ap.add_argument("--refresh", nargs="?", const="all", choices=["all", "tiles", "objects", "precovery"],
                    help="re-download fixtures and JPL truth (network)")
    ap.add_argument("--select", action="store_true", help="re-pick tiles and objects (network; rewrites manifest.json)")
    ap.add_argument("--forced", action="store_true", help="forced measurements on DECam CCDs vs JPL (network)")
    ap.add_argument("--extend", action="store_true", help="extend from a short arc with archival images; rewrites its fixtures (network)")
    ap.add_argument("--multiyear", metavar="FIXTURE", help="the multi-year linker on the public fixture folder (offline; needs the "
                    "native kernels and --kernel)")
    ap.add_argument("--kernel", help="JPL DE440s kernel (de440s.bsp) for --multiyear")
    ap.add_argument("--work", help="--multiyear: keep seeds and catalogues in this folder (reused on the next run)")
    ap.add_argument("--net-cache", default=None, help="cache for downloads that are not fixtures (default: $ORBITSIFT_CACHE, else a temp dir)")
    a = ap.parse_args()
    nc = a.net_cache or USER_CACHE or str(Path(tempfile.gettempdir()) / "orbitsift-validation-net")
    if a.select:
        with use_cache(nc):
            select()
        return
    if a.refresh:
        refresh(nc, None if a.refresh == "all" else a.refresh)
        return
    if a.forced:
        forced(nc)
        return
    if a.extend:
        extend_refresh()
        return
    offline()
    if a.multiyear:
        if not a.kernel:
            sys.exit("--multiyear needs --kernel (a JPL DE440s .bsp file)")
        sys.exit(0 if multiyear_recall(a.multiyear, a.kernel, a.work)["ok"] else 1)
    import fixtures_bundle
    if not fixtures_bundle.complete():
        sys.exit("validation fixtures not present: see benchmarks/fixtures_bundle.py (the bundle is available on request, "
                 "or rebuild it with --refresh and --extend)")
    sys.exit(1 if report(quick=a.quick)[2] else 0)


if __name__ == "__main__":
    main()
