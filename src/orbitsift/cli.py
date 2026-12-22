"""Command-line interface: ``orbitsift <command> --help`` for each command.

Every command also takes ``--json`` (one JSON document on stdout, the human text goes to stderr),
``--dry-run`` (report what would be fetched or computed, do nothing) and ``--force`` (recompute an output
that is up to date). Exit codes are in ``EXIT``; the JSON schemas in docs/cli.md.
"""
import argparse
import contextlib
import hashlib
import http.client
import json
import math
import os
import sys
import time
import traceback
import urllib.error
from pathlib import Path

import numpy as np

from . import __version__, ades, catalog, config, net, plugins, tiles

SCHEMA = "orbitsift/1"
EXIT = {"ok": 0, "no_result": 1, "bad_input": 2, "network": 3, "internal": 4, "interrupted": 130}
VETOES = ("miss", "crtrail", "intra", "kep", "near", "static", "nights", "kepler")   # vet's veto_<name> flags
KNOWN_MATCH_ARCSEC = 120.0          # verdict known:<name> when a known object is predicted this close
CONFIRM = {"nights": 2, "rms_arcsec": 0.12, "dmag": 0.5}   # >= 2 new nights, fit rms, |median mag offset|
NET_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException, net.ServiceError)


class BadInput(Exception):
    """Wrong arguments or input files (exit 2)."""


class NoResult(Exception):
    """The command ran but found nothing (exit 1); ``verdict`` says what."""

    def __init__(self, verdict, message):
        super().__init__(message)
        self.verdict = verdict


def _dump(obj, path, a=None):
    if a is not None and getattr(a, "key", None):
        obj["inputs"] = dict(key=a.key, orbitsift=__version__)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(f"wrote {path}")


def _clean(x):
    """JSON-safe copy: numpy to Python, non-finite floats to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "tolist"):
        return _clean(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


# presets of link --mode: mid 15-30 AU (Uranus Trojans, Centaurs); far 80-1500 AU (extreme TNOs, distant planets):
# seeds over 120 days, and vet keeps only >= 5-night links with a bound two-body fit within 0.3"
MODES = dict(tno={}, mid=dict(dist_min=15.0, dist_max=30.0, dtmax=20.0),
             far=dict(dist_min=80.0, dist_max=1500.0, dtmax=120.0, survive_nights=5, kepler_rms_max=0.3),
             multiyear=dict(dist_min=80.0, dist_max=3000.0, passes=((80.0, 150.0, 120.0), (150.0, 300.0, 250.0), (300.0, 3000.0, 600.0)),
                            survive_nights=4, kepler_rms_max=0.3),
             dense=dict(dist_min=25.0, dist_max=80.0))
# multiyear: 3 nights within 120 / 250 / 600 days seed a link at 80-150 / 150-300 / 300-3000 AU, which is then extended over
# every night of every year; for slow movers that the archive caught on scattered nights only (vet: bound fit within 0.3")
# dense: the anchor linker of orbitsift.dense (exposure cap, clump mask, same-night partners), 25-80 AU; one tile
NEAR_PASSES = (("N", 8.0, 14.0, 20.0), ("F", 14.0, 35.0, 40.0))   # name, AU min, AU max, seed nights within [d]
NEAR_MARGIN = 2.5            # deg of data around the core: an 8-AU object moves degrees in 40 days
NEAR_KW = dict(sig=0.2, dgam=2e-3, nmin=4, dmag=1.0, rcap=900.0, vfac=1.1, curvature=True)


def _near_core(box, t):
    """Near mode: (core box, data box = core + NEAR_MARGIN, the data box's tiles)."""
    core = [t["ra0"], t["ra1"], t["dec0"], t["dec1"]] if t else list(box)
    mr = NEAR_MARGIN / np.cos(np.radians(min(89.0, max(abs(core[2]), abs(core[3])) + NEAR_MARGIN)))
    data = [core[0] - mr, core[1] + mr, max(core[2] - NEAR_MARGIN, -90.0), min(core[3] + NEAR_MARGIN, 90.0)]
    return core, data, tiles.tiles_in(*data)


BLOCK_RMS_MAX = 0.25         # cross-tile: at 3x3 density the default 0.5" lets real links grow with chance detections
BLOCK_MAX_DETECTIONS = 200000  # cross-tile blocks with more detections (deep fields) are skipped


def _region(a):
    """(box, tile or None, tag) from --tile / --box."""
    if a.tile:
        t = tiles.tile(*a.tile)
        return t["box"], t, t["id"]
    if getattr(a, "box", None):
        ra0, ra1, dec0, dec1 = a.box
        return [ra0, ra1, dec0, dec1], None, f"box_{ra0:g}_{ra1:g}_{dec0:g}_{dec1:g}"
    raise BadInput("give --tile RA DEC or --box RA0 RA1 DEC0 DEC1")


def _obs(path, trk):
    obs = ades.read(path)
    if trk is None:
        if len(obs) != 1:
            raise BadInput(f"{path} holds {len(obs)} tracks ({', '.join(obs)}): choose one with --trk")
        trk = next(iter(obs))
    if trk not in obs:
        raise BadInput(f"track {trk} not in {path}")
    return trk, obs[trk]


def _arc(obs, cfg):
    from .orbit import Arc
    return Arc([o["mjd"] for o in obs], [o["ra"] for o in obs], [o["dec"] for o in obs], cfg["orbit"]["sigma"],
               [o["stn"] or cfg["site"] for o in obs])


def _fit(arc, cfg, quiet=False, backend="internal", obs=None, bound=True):
    """Best orbit of arc; backend 'findorb' fits ``obs`` (ades.read rows) with Find_Orb instead (orbit.info
    holds its details: version, ephemeris, rejected observations, its own elements at arc.t0)."""
    from . import orbit
    t = time.time()
    if backend == "findorb":
        from .external import findorb_fit
        r = findorb_fit(obs, cfg["orbit"]["sigma"], cfg["site"], arc.t0)
        o = r and r[0]
        if o is not None:
            o.info = r[1]
    else:
        o = orbit.fit(arc, cfg["orbit"]["r_min"], cfg["orbit"]["r_max"], bound=bound)
    if o is None:
        raise NoResult("no_bound_orbit", "no bound orbit fits these observations") if bound else NoResult("no_orbit", "no orbit found")
    if not quiet:
        e, h = o.elements(), orbit.helio_elements(o.x0, o.v0, o.t0)
        if backend == "findorb":
            f = o.info["findorb"]
            print(f"Find_Orb {f['version']} ({f['ephemeris']}): {f['n_rejected']} of {len(arc)} observations rejected, "
                  f"epoch JD {o.t0:.5f}")
        print(f"{len(arc)} obs, arc {arc.days:.0f} d, rms {o.rms:.3f}\", r {o.r:.2f} AU ({time.time() - t:.0f} s)")
        print(f"  barycentric  a {e['a']:.2f} AU  e {e['e']:.3f}  i {e['i']:.2f} deg")
        print(f"  heliocentric a {h['a']:.2f} AU  e {h['e']:.3f}  i {h['i']:.2f} deg  node {h['node']:.2f}  peri {h['peri']:.2f}  M {h['M']:.2f}")
        if arc.days < 300:
            print("  short arc: a and e are poorly constrained, see the sample spread (--samples)")
    return o


def _mags(obs):
    by = {}
    for o in obs:
        if o["mag"] is not None:
            by.setdefault(o["band"], []).append(o["mag"])
    return {b: float(np.median(m)) for b, m in by.items()}


def link_point_sources(rows, min_snr=4.0, max_offset=1.0, max_bad=1):
    """The input detections measured on their own images (forced's validation rows): those measured at S/N >= min_snr
    within max_offset ["] whose PSF width ratio is outside the point-source window (images.point_like) are not point
    sources; more than max_bad of them reject the link (a cosmic-ray or artefact link can fit an orbit to 0.1").
    -> dict(tested, not_point, passed)."""
    from . import images
    t = [r for r in rows if r.get("snr_fit", 0) >= min_snr and np.hypot(*r.get("offset", [9, 9])) <= max_offset]
    bad = [r for r in t if not images.point_like(r["snr_fit"], r.get("s_ratio", 0))]
    return dict(tested=len(t), not_point=len(bad), passed=len(bad) <= max_bad)


def _confirm(arc, points, mags, rms, bound=True):
    """The confirmation rules on new detections of a tracked object: points [(mjd, mag, band)], rms ["] and
    boundness of the orbit fitted to arc + points. -> (verdict, checks). The known-object check is not part
    of it (do it on the full arc: vet --ident, or a wide sb_ident / MPC search)."""
    from .precovery import mag_in
    arc_nights = set(catalog.night(arc.mjd).tolist())
    nights = sorted({int(catalog.night(m)) for m, _, _ in points} - arc_nights)
    dm = [m - mag_in(mags, b) for _, m, b in points if m is not None]
    dmag = float(np.median(dm)) if dm else None
    checks = dict(new_nights=len(nights), nights_ok=len(nights) >= CONFIRM["nights"], rms_arcsec=rms,
                  rms_ok=bool(bound and rms is not None and rms <= CONFIRM["rms_arcsec"]), bound=bool(bound),
                  dmag=dmag, mag_ok=dmag is not None and abs(dmag) <= CONFIRM["dmag"], known_checked=False)
    bad = [k for k in ("nights", "rms", "mag") if not checks[f"{k}_ok"]]
    return ("consistent" if not bad else "not_consistent:" + ",".join(bad)), checks


# ---- results (also stored in each output file as "summary", so an up-to-date re-run returns it) ----

def _link_rows(doc):
    return [dict(index=k, nights=l["nights"], n=l["n"], dist_au=l["dist_au"], rms_arcsec=l["rms"], V=l["V"], ra=l["ra"],
                 dec=l["dec"]) for k, l in enumerate(doc["links"])]


def _link_summary(doc, tag):
    s = dict(verdict="not_searched" if doc.get("not_searched") else "linked" if doc["links"] else "no_links", region=tag,
             source=doc.get("source", "nsc_dr2"), detections=doc["n_detections"], nights=doc["nights"],
             n_links=len(doc["links"]), edge_links_dropped=doc["edge_links_dropped"], links=_link_rows(doc))
    for k in ("not_searched", "tiles_left_out"):
        if doc.get(k):
            s[k] = doc[k]
    return s


def _link_verdict(v):
    vetoes = [w for w in VETOES if v.get(f"veto_{w}")]
    vetoes += [f"plugin_{n}" for n in v.get("veto_plugins", [])]
    if v["survives"]:
        k = v.get("known") or []
        return (f"known:{k[0][0]}" if k and k[0][1] <= KNOWN_MATCH_ARCSEC else "survives"), vetoes
    return ("vetoed:" + ",".join(vetoes) if vetoes else "unchecked:static_query_failed"), vetoes


def _vet_summary(doc):
    rows = _link_rows(doc)
    for r, l in zip(rows, doc["links"]):
        v = l["vet"]
        r["verdict"], r["vetoes"] = _link_verdict(v)
        r["known_checked"] = "known" in v
        r["known"] = [dict(name=n, dist_arcsec=d, V=m) for n, d, m in v.get("known", [])]
        r["kepler"] = v.get("kepler")
        r["plugins"] = v.get("plugins", {})
    verdicts = [r["verdict"] for r in rows]
    top = ("candidates" if "survives" in verdicts else "known_only" if any(x.startswith("known:") for x in verdicts)
           else "no_survivors")
    return dict(verdict=top, region=(doc.get("tile") or {}).get("id"), n_links=len(rows),
                survivors=sum(l["vet"]["survives"] for l in doc["links"]), vetted=doc["vetted"],
                complete=not any(x.startswith("unchecked") for x in verdicts), links=rows)


# ---- commands ----

def cmd_fetch(a, cfg):
    box, t, tag = _region(a)
    rows = catalog.orphans(box)
    ex = catalog.exposures(box)
    d = catalog.detections(rows)
    c = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2)
    n = tiles.nights_covering(ex, *c)[0]
    print(f"{tag}: {len(rows)} single-night objects, {len(d['ra'])} after cuts and static veto "
          f"({len(d['ra']) / tiles.area(box):.0f}/deg2) on {len(np.unique(d['night']))} nights; "
          f"{len(ex['mjd'])} DECam exposures nearby, {len(n)} nights cover the centre. Cached in {config.cache_dir()}")
    return dict(verdict="fetched", region=tag, box=box, single_night_objects=len(rows), detections=len(d["ra"]),
                nights=int(len(np.unique(d["night"]))), exposures=len(ex["mjd"]), nights_covering_centre=len(n),
                cache_dir=str(config.cache_dir()))


def _rows_file(a):
    """--rows: a rows file, or a folder of tile files <tile id>.csv.gz (then --tile says which)."""
    p = Path(a.rows)
    if p.is_dir():
        if not a.tile:
            raise BadInput("--rows DIR holds one file per tile: give --tile RA DEC")
        p = p / f"{tiles.tile(*a.tile)['id']}.csv.gz"
    if not p.exists():
        raise BadInput(f"{p}: no such rows file")
    return p


def _detections(a, box):
    """(n single-night rows, detections) from NSC DR2, from a local table of standard rows (--rows: cleaned by whoever
    made it, so no shape cut here), or from a source plugin (--source)."""
    if getattr(a, "rows", None):
        from .multiyear import read_rows
        rows = [r for r in read_rows(_rows_file(a)) if (float(r["ra"]) - box[0]) % 360 <= box[1] - box[0] and box[2] <= float(r["dec"]) <= box[3]]
        return len(rows), catalog.detections(rows, fwhm_range=(0.0, 99.0))
    if not getattr(a, "source", None):
        rows = catalog.orphans(box)
        return len(rows), catalog.with_sites(catalog.detections(rows))
    src = plugins.get("sources").get(a.source)
    if src is None:
        raise BadInput(f"no working source plugin '{a.source}' (see orbitsift plugins)")
    d = {k: np.asarray(v) for k, v in src.detections(list(box)).items()}
    return len(d["ra"]), d


def cmd_link(a, cfg, out=None):
    from .link import link_detections
    box, t, tag = _region(a)
    p = dict(cfg["link"])
    mode = getattr(a, "mode", "tno")
    p.update({k: v for k, v in MODES[mode].items() if k in p})
    if mode != "tno":
        p["mode"] = mode
    for k, v in (("dist_min", a.dist and a.dist[0]), ("dist_max", a.dist and a.dist[1]), ("dtmax", a.dtmax), ("nmin", a.min_nights)):
        if v:
            p[k] = v
    blocks = getattr(a, "blocks", 1) or 1
    left, dense = [], False                    # tiles of the block left out as too dense; the centre was one
    local = getattr(a, "rows", None)
    if local and (blocks > 1 or getattr(a, "near", False) or getattr(a, "source", None)):
        raise BadInput("--rows links one local table: no --blocks, --near or --source")
    if local and mode == "dense" and not a.exposures:
        raise BadInput("--mode dense with --rows needs --exposures (the table of the rows' exposures)")
    if getattr(a, "near", False):
        if blocks > 1 or getattr(a, "source", None):
            raise BadInput("--near takes neither --blocks nor --source")
        return _link_near(a, cfg, box, t, tag, out)
    if mode == "dense" and (blocks > 1 or getattr(a, "source", None)):
        raise BadInput("--mode dense links one region of NSC DR2 (it needs the exposures): no --blocks, no --source")
    if blocks > 1:                           # cross-tile: the n x n neighbours' rows, links kept in the centre tile
        if not t or getattr(a, "source", None):
            raise BadInput("--blocks needs --tile and NSC DR2 (no --source)")
        rows = catalog.block_orphans(t, tiles.block(t, blocks), left_out=left)
        n_rows, d = len(rows), catalog.with_sites(catalog.detections(rows))
        p["rms_max"] = BLOCK_RMS_MAX
        dense = len(d["ra"]) > BLOCK_MAX_DETECTIONS or t["id"] in left
        if dense:
            print(f"{tag}: too dense ({len(d['ra'])} detections in the {blocks}x{blocks} block, max {BLOCK_MAX_DETECTIONS}, "
                  f"or > {catalog.MAX_DENSITY}/deg2 in the tile): not searched")
            d = {k: v[:0] for k, v in d.items()}
    else:
        n_rows, d = _detections(a, box)
    t0 = time.time()
    kw = {k: v for k, v in p.items() if k != "mode"}
    dinfo = None
    if mode == "dense":
        from . import _native, dense as anchor
        if not hasattr(_native.lib, "dense_link") and len(d["ra"]) > 20000:
            print(f"{tag}: orbitsift-native is not installed: the Python linker takes ~1000 times longer than the compiled "
                  "one on a tile this size (pip install ./native)")
        ex, foot = None if local else catalog.exposures(box), {}
        if local:
            from .multiyear import read_exposures
            ex = read_exposures(a.exposures)
            if "radius" in ex:                   # a table of single detectors: its footprint instead of DECam's
                r = 3600 * float(np.nanmedian(ex["radius"]))
                foot = dict(rmiss=r, rcov=r + 400.0)
        links, dinfo = anchor.link_tile(d, ex, (box[0] + box[1]) / 2, (box[2] + box[3]) / 2, cfg["site"],
                                       p["dist_min"], p["dist_max"], dtmax=p["dtmax"], nmin=p["nmin"], dmag=p["dmag"], **foot)
        if dinfo["too_dense"]:
            print(f"{tag}: too dense ({dinfo['rows_linked']} rows after the exposure cap and the clump mask, max "
                  f"{anchor.MAX_ROWS}): not searched")
    elif "passes" in MODES[mode]:                 # multi-year: distance passes whose seed windows span seasons
        p["passes"] = [list(x) for x in MODES[mode]["passes"]]
        links = _one_per_object([dict(l, passname=f"{r0:g}-{r1:g}") for r0, r1, dt in MODES[mode]["passes"]
                                 for l in link_detections(d, (box[0] + box[1]) / 2, (box[2] + box[3]) / 2, cfg["site"],
                                                          **dict(kw, dist_min=r0, dist_max=r1, dtmax=dt))])
    else:
        links = link_detections(d, (box[0] + box[1]) / 2, (box[2] + box[3]) / 2, cfg["site"], **kw)
    edge = 0
    if t:
        core = [l for l in links if tiles.in_core(t, l["ra"], l["dec"])]
        edge, links = len(links) - len(core), core
    doc = dict(orbitsift=__version__, tile=t, box=box, site=cfg["site"], params=p, n_orphans=n_rows,
               n_detections=len(d["ra"]), nights=int(len(np.unique(d["night"]))), seconds=round(time.time() - t0, 1),
               edge_links_dropped=edge, links=links)
    if blocks > 1:
        doc["blocks"] = blocks
        doc["tiles_left_out"] = left
        if dense:
            doc["not_searched"] = "too_dense"
    if dinfo is not None:
        doc["dense"] = dinfo
        if dinfo["too_dense"]:
            doc["not_searched"] = "too_dense"
    if getattr(a, "source", None):
        doc["source"] = a.source
    if local:
        doc["source"] = "rows"
        doc["tables"] = dict(rows=str(_rows_file(a)), exposures=a.exposures)
    print(f"{tag}: {len(d['ra'])} detections, {doc['nights']} nights -> {len(links)} links "
          f"(>= 5 nights: {sum(l['nights'] >= 5 for l in links)}) in {doc['seconds']} s")
    doc["summary"] = _link_summary(doc, tag)
    _dump(doc, out or a.out, a)
    return doc


def _one_per_object(links):
    """Links of several passes, longest and tightest first, dropping any that shares >= 2 detections with a kept one."""
    keep, own = [], {}
    for l in sorted(links, key=lambda l: (-l["nights"], l["rms"])):
        hit = {}
        for x in l["ids"]:
            for o in own.get(x, ()):
                hit[o] = hit.get(o, 0) + 1
        if not any(v >= 2 for v in hit.values()):
            for x in l["ids"]:
                own.setdefault(x, []).append(len(keep))
            keep.append(l)
    return keep


def _link_near(a, cfg, box, t, tag, out):
    """Near mode: 8-35 AU, any direction of motion, two passes, seeds only from the core (the tile's cell or the box);
    every pair is tried in exactly one core, the margin supplies the later nights. Links are kept wherever their mean
    falls (neighbouring cores can report the same object: merge on shared detections)."""
    from .link import link_detections
    core, data, ts = _near_core(box, t)
    centre, left = tiles.tile((core[0] + core[1]) / 2, (core[2] + core[3]) / 2), []
    rows = catalog.block_orphans(centre, ts, left_out=left)
    d = catalog.with_sites(catalog.detections(rows, veto="lsnd"))
    ra0, dec0 = (core[0] + core[1]) / 2, (core[2] + core[3]) / 2
    amask = ((d["ra"] - core[0]) % 360 < core[1] - core[0]) & (d["dec"] >= core[2]) & (d["dec"] < core[3])
    t0, links = time.time(), []
    for name, rmin, rmax, dtmax in NEAR_PASSES:
        for l in link_detections(d, ra0, dec0, cfg["site"], rmin, rmax, dtmax=dtmax, amask=amask,
                                 ext_days=3 * dtmax, **NEAR_KW):
            links.append(dict(l, passname=name))
    keep = _one_per_object(links)
    p = dict(near=True, dist_min=8.0, dist_max=35.0, passes=[list(x) for x in NEAR_PASSES], margin=NEAR_MARGIN, **NEAR_KW)
    doc = dict(orbitsift=__version__, tile=t, box=core, data_box=data, site=cfg["site"], params=p, n_orphans=len(rows),
               n_detections=len(d["ra"]), nights=int(len(np.unique(d["night"]))), seconds=round(time.time() - t0, 1),
               edge_links_dropped=0, links=keep, tiles_left_out=left)
    if centre["id"] in left:
        doc["not_searched"] = "too_dense"
    print(f"{tag} (near, core + {NEAR_MARGIN} deg): {len(d['ra'])} detections, {doc['nights']} nights -> {len(keep)} links "
          f"(>= 5 nights: {sum(l['nights'] >= 5 for l in keep)}) in {doc['seconds']} s")
    doc["summary"] = _link_summary(doc, tag)
    _dump(doc, out or a.out, a)
    return doc


def _vet_table(doc):
    print(" #  nights  dist   rms\"   V     RA        Dec      result")
    for k, l in enumerate(doc["links"]):
        v = l["vet"]
        why = [w for w in VETOES if v.get(f"veto_{w}")]
        why += [f"plugin:{n}" for n in v.get("veto_plugins", [])]
        res = "SURVIVES" if v["survives"] else ("veto " + ",".join(why) if why else "static check failed (TAP)")
        if v.get("known"):
            res += "  known nearby: " + ", ".join(f"{n} ({d:.0f}\")" for n, d, _ in v["known"][:3])
        print(f"{k:2d}  {l['nights']:5d}  {l['dist_au']:5.0f}  {l['rms']:.3f}  {l['V']:4.1f}  {l['ra']:9.4f} {l['dec']:+8.4f}  {res}")


def cmd_vet(a, cfg, doc=None, out=None):
    from . import vet
    if doc is None:
        doc = json.load(open(a.links))
        if "links" not in doc:
            raise BadInput(f"{a.links}: not a 'link' output file")
    if doc.get("source"):
        raise BadInput(f"links from source '{doc['source']}': the core vetoes use NSC DR2 data; vet them with that "
                       "source's own vetter plugin (links of local tables, 'rows': docs/RUBIN.md)")
    vet.vet(doc, cfg["site"], static=not a.no_static, kepler=not a.no_kepler, ident=a.ident, vetters=plugins.get("vetters"),
            **cfg["vet"])
    _vet_table(doc)
    print(f"{doc['vetted']['survivors']} of {len(doc['links'])} links survive")
    doc["summary"] = _vet_summary(doc)
    _dump(doc, out or a.out, a)
    return doc["summary"]


def _fit_summary(trk, od, pct=None):
    return dict(verdict="fitted", trk=trk, n_obs=od["n"], arc_days=od["arc_days"], rms_arcsec=od["rms_arcsec"], r_au=od["r_au"],
                bound=od["bound"], short_arc=od["arc_days"] < 300, frame=od["frame"], center=od["center"],
                t0_jd_tdb=od["t0_jd_tdb"], elements_bary=od["elements_bary"], elements_helio=od["elements_helio"],
                sample_percentiles=pct, **({k: od[k] for k in ("backend", "findorb")} if "findorb" in od else {}))


def _odict(o):
    """Orbit JSON, with the backend's details when it is not the internal fit."""
    return {**o.to_dict(), **getattr(o, "info", {})}


def cmd_fit(a, cfg):
    from . import orbit
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    if a.r_min:
        cfg["orbit"]["r_min"] = a.r_min
    backend, warn = a.backend, []
    if backend == "auto":                               # multi-season arcs: Find_Orb (perturbations) when installed
        backend = "internal"
        if 1 + int((np.diff(np.sort(arc.mjd)) > 120).sum()) >= cfg["orbit"]["findorb_min_seasons"]:
            from .external import findorb_exe
            try:
                findorb_exe()
                backend = "findorb"
            except FileNotFoundError:
                warn.append(f"long_arc_internal_fit: arc of >= {cfg['orbit']['findorb_min_seasons']} seasons fitted with the internal "
                            "two-body orbit (no planetary perturbations, uncertainties too small); install Find_Orb (ORBITSIFT_FINDORB or fo on PATH)")
                print("warning: " + warn[-1], file=sys.stderr)
    o = _fit(arc, cfg, backend=backend, obs=obs, bound=not a.unbound)
    out = dict(trk=trk, orbit=_odict(o))
    if a.samples:                                       # Find_Orb: linear draws from its covariance, at its epoch
        S = orbit.sample(arc, o, a.samples, "linear" if backend == "findorb" else "auto", bound=not a.unbound)
        el = np.array([[orbit.elements(s[:3], s[3:])[k] for k in ("a", "e", "i")] for s in S])
        pct = {k: np.percentile(el[:, j], [5, 50, 95]).round(3).tolist() for j, k in enumerate(("a", "e", "i"))}
        print(f"  {len(S)} samples, barycentric 5/50/95%: a {pct['a']}  e {pct['e']}  i {pct['i']}")
        out.update(samples=np.round(S, 10).tolist(), samples_frame=[o.frame, o.center], sample_percentiles=pct)
    out["summary"] = _fit_summary(trk, out["orbit"], out.get("sample_percentiles"))
    if warn:
        out["warnings"] = out["summary"]["warnings"] = warn
    _dump(out, a.out, a)
    return out["summary"]


def cmd_precover(a, cfg):
    from . import orbit, precovery
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    S = orbit.sample(arc, o, a.samples)
    p = dict(cfg["precovery"])
    mags = _mags(obs)
    res = precovery.search(arc, S, mags, cfg["site"], max_tiles=a.max_tiles, **p)
    print(f"{len(res['candidates'])} candidates; best:")
    for c in res["candidates"][:10]:
        print(f"  {c['exposure']}  {c['band']}  {c['mag']:.2f}  n={c['n']}  rms {c['rms']:.3f}\"  a {c['elements']['a']:.1f}")
    rows = []
    for k, c in enumerate(res["candidates"]):
        v, checks = _confirm(arc, [(q["mid"], q["mag"], q["band"]) for q in c["points"]], mags, c["rms"], c["bound"])
        rows.append(dict(index=k, exposure=c["exposure"], mjd=c["mid"], band=c["band"], mag=c["mag"], n=c["n"],
                         rms_arcsec=c["rms"], bound=c["bound"], a_au=c["elements"]["a"], e=c["elements"]["e"],
                         i=c["elements"]["i"], verdict=v, checks=checks))
    vs = [r["verdict"] for r in rows]
    summary = dict(verdict="consistent" if "consistent" in vs else "not_consistent" if rows else "no_candidates", trk=trk,
                   searched_exposures=res["n_exposures"], expected_detections=res["expected"], tiles=res["tiles"],
                   tiles_searched=res["tiles_searched"], n_candidates=len(rows), n_consistent=vs.count("consistent"),
                   candidates=rows[:50], confirm_rules=CONFIRM)
    _dump(dict(trk=trk, orbit=o.to_dict(), **res, summary=summary), a.out, a)
    return summary


def _forced_end(a, cfg):
    return a.end or cfg["forced"]["end"] or str(np.datetime64("today"))


def cmd_forced(a, cfg):
    import importlib.util
    from . import images, orbit
    if a.measure_backend == "photutils" and importlib.util.find_spec("photutils") is None:
        raise BadInput("photutils is not installed: pip install 'orbitsift[photutils]'")
    measure = images.measure_photutils if a.measure_backend == "photutils" else images.measure
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    S = orbit.sample(arc, o, a.samples)
    f = cfg["forced"]
    start, end = a.start or f["start"], _forced_end(a, cfg)
    from astropy.time import Time
    T = images.ccd_targets(S, o.t0, Time(start).mjd, Time(end).mjd, a.max_ext or f["max_ext"], cfg["site"])
    print(f"{len(T)} public DECam CCDs contain the prediction")
    ddir = Path(a.download_dir) if a.download_dir else config.cache_dir() / "ccd"
    if T:                                              # Gaia stars of every CCD in a few bulk queries
        RA, DE = orbit.predict(S[:1], o.t0, np.array([h["mjd_arch"] for h in T]), cfg["site"])
        images.gaia_prefetch(list(zip(RA[0], DE[0])))
    R, stamps = [], []
    for h in T:
        p = images.retrieve(h, ddir)
        rep = [x for x in obs if abs(x["mjd"] - images.mjd_of(h["file_dateobs"])) < 0.1]

        def pred(mid):
            near = [x for x in rep if abs(x["mjd"] - mid) < 30 / 86400]
            if near:                                   # exposure of a reported detection: validation
                return near[0]["ra"], near[0]["dec"], np.eye(2) * 0.3 ** 2
            RA, DE = orbit.predict(S, o.t0, [mid], cfg["site"])
            xy = np.c_[((RA[:, 0] - RA[0, 0] + 180) % 360 - 180) * np.cos(np.radians(DE[0, 0])) * 3600, (DE[:, 0] - DE[0, 0]) * 3600]
            lo, hi = np.percentile(xy, [0.5, 99.5], 0)
            m = ((xy >= lo) & (xy <= hi)).all(1)
            return float(RA[0, 0]), float(DE[0, 0]), np.cov(xy[m].T) + np.eye(2) * 1e-4
        try:
            r, st = measure(p, pred)
        except (net.ServiceError, urllib.error.URLError) as e:     # a calibration query that got no answer: unknown, not absent
            r, st = dict(file=p.name, err=repr(e), failed="network"), None
        except Exception as e:
            r, st = dict(file=p.name, err=repr(e)), None
        r["validation"] = any(abs(x["mjd"] - r.get("mid", 0)) < 30 / 86400 for x in rep)
        r["accepted"] = bool(not r.get("err") and not r["validation"] and r.get("snr_fit", 0) >= (a.min_snr or f["min_snr"])
                             and r.get("dmah_psf", 99) <= 3 and images.point_like(r.get("snr_fit", 0), r.get("s_ratio", 0)) and r.get("stars", {}).get("n", 0) >= 3)
        R.append(r)
        if st:
            stamps.append((st, f"{r['date_obs'][:10]} {r['filt']} S/N {r.get('snr_fit', 0):.0f}" + (" (val)" if r["validation"] else "")))
        print(f"  {r['file']:40s} {r.get('filt', ''):2s} S/N {r.get('snr_fit', float('nan')):5.1f}  offset {np.round(r.get('offset', [np.nan] * 2), 2)}"
              f"  {'VALIDATION' if r['validation'] else 'accepted' if r['accepted'] else r.get('err', '')}")
    val = [r for r in R if r["validation"] and "offset" in r]
    vrms = None
    if val:
        off = np.array([r["offset"] for r in val])
        vrms = float(np.sqrt(np.mean(off ** 2)))
        print(f"validation on {len(val)} reported detections: rms offset {vrms:.3f}\" per coordinate")
    paths = [ddir / r["file"] for r in R if "err" not in r]
    for r in R:
        if r["accepted"]:
            r["static"] = images.static_check(r, paths)
            if sum(s["snr"] > 5 for s in r["static"]) >= 2:
                r["accepted"] = False
                r["reject"] = "source at the same sky position on other nights (static)"
    if a.plot and stamps:
        images.montage([s for s, _ in stamps], [l for _, l in stamps], f"{trk}_forced.png")
    print(f"{sum(r['accepted'] for r in R)} measurements accepted by the default cuts: inspect them before export")
    acc = [r for r in R if r["accepted"]]
    verdict, checks = "no_accepted_measurements", None
    if acc:
        a2 = arc.extend([r["mid"] for r in acc], [r["ra"] for r in acc], [r["dec"] for r in acc], site=cfg["site"])
        try:
            o2 = _fit(a2, cfg, True, a.backend, obs + [dict(mjd=r["mid"], ra=r["ra"], dec=r["dec"], stn=cfg["site"], astCat="Gaia3")
                                                     for r in acc])
        except NoResult:
            o2 = None
        verdict, checks = _confirm(arc, [(r["mid"], r.get("mag"), r["filt"]) for r in acc], _mags(obs),
                                   o2.rms if o2 else None, bool(o2 and o2.bound))
    point = link_point_sources(val)
    if not point["passed"]:
        verdict = "rejected:link_not_point_like"
    failed = sum(r.get("failed") == "network" for r in R)
    if failed:
        print(f"{failed} CCD(s) not measured because a service did not answer: re-run (downloads and answers are cached)")
    summary = dict(verdict=verdict, trk=trk, ccds=len(T), measured=sum("err" not in r for r in R), failed=failed, complete=not failed,
                   validation=dict(n=len(val), rms_arcsec=vrms, **point), accepted=len(acc), checks=checks, confirm_rules=CONFIRM,
                   measurements=[dict(file=r["file"], date_obs=r.get("date_obs"), filt=r.get("filt"), snr=r.get("snr_fit"),
                                      validation=r["validation"], accepted=r["accepted"],
                                      reason=r.get("reject") or r.get("err")) for r in R])
    _dump(dict(trk=trk, orbit=o.to_dict(), measurements=R, summary=summary), a.out, a)
    return summary


def cmd_extend(a, cfg):
    from astropy.time import Time

    from . import extend, orbit
    from .precovery import mag_in
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    mags = _mags(obs)
    names = [x.strip() for x in a.archives.split(",") if x.strip()]
    bad = set(names) - set(extend.ARCHIVES)
    if bad:
        raise BadInput(f"unknown archive(s) {', '.join(sorted(bad))} (choose from {', '.join(extend.ARCHIVES)})")
    V = mag_in(mags, "r") + 0.3                                  # TNO V - r ~ 0.3
    start, end = a.start, a.end or str(np.datetime64("today"))
    R = extend.run(arc, V, start, end, names, a.samples, a.ssois_clones, a.max_ext, a.max_exposures, a.per_night, a.max_iter,
                   a.min_snr, cfg["orbit"]["r_min"], cfg["orbit"]["r_max"], cloud=a.cloud, loo=a.loo,
                   exposures=a.exposures, allow_ssois=a.allow_ssois, allow_cutouts=a.allow_cutouts)
    pts = R["points"]
    o = R["orbit"]
    if a.backend == "findorb" and pts:                          # the reported fit (the search itself uses the internal one)
        o = _fit(R["arc"], cfg, True, "findorb", obs + [dict(mjd=p["mid"], ra=p["ra"], dec=p["dec"], rmsRA=max(p["sig"], 0.05),
                                                           rmsDec=max(p["sig"], 0.05), stn=p["site"], astCat="Gaia3") for p in pts])
    nights = sorted({p["night"] for p in pts})
    tested = {p["night"] for p in pts if p["static"] == "passed"}     # nights with no other-night frame do not count
    loo = R.get("leave_one_out")
    dm = [p["mag"] - (V - 0.3) for p in pts if p["mag"] is not None]      # Gaia-G zero points; TNO G - r ~ 0
    dmag = float(np.median(dm)) if dm else None
    sp = R["second_pass"]
    checks = dict(new_nights=len(nights), static_tested_nights=len(tested), nights_ok=len(tested) >= CONFIRM["nights"],
                  rms_arcsec=o.rms if o else None,
                  rms_ok=bool(o and o.bound and o.rms <= CONFIRM["rms_arcsec"]), bound=bool(o and o.bound), dmag=dmag,
                  mag_ok=dmag is not None and abs(dmag) <= CONFIRM["dmag"], second_pass=sum(s["ok"] for s in sp),
                  second_pass_ok=bool(sp) and all(s["ok"] for s in sp),
                  loo_ok=bool(loo) and all(z["passed"] is not False for z in loo.values()), known_checked=False)
    bad = [k for k in ("nights", "rms", "mag", "second_pass", "loo") if not checks[f"{k}_ok"]]
    verdict = "consistent" if pts and not bad else ("not_consistent:" + ",".join(bad) if pts else "no_new_nights")
    for p in pts:
        print(f"  {Time(p['mid'], format='mjd').iso[:16]} {p['inst']:8s} {p['filt']:3s} S/N {p['snr']:5.1f}  shape {p['shape']:.2f}  "
              f"G {p['mag']:.2f}  sigma {p['sig']:.3f}\"")
    if o:
        h = orbit.helio_elements(o.x0, o.v0, o.t0)
        print(f"{len(pts)} new points on {len(nights)} new nights; arc {arc.days:.0f} -> {R['arc'].days:.0f} d, rms {o.rms:.3f}\", "
              f"a {h['a']:.2f} AU e {h['e']:.3f} i {h['i']:.2f} deg")
    for inst in sorted({x["inst"] for x in R["listed"]}):                 # login archives: what to request, by hand
        L = [x for x in R["listed"] if x["inst"] == inst]
        print(f"  listed only: {len(L)} {inst} exposures ({Time(L[0]['mjd'], format='mjd').iso[:10]} .. "
              f"{Time(L[-1]['mjd'], format='mjd').iso[:10]}, ids in the output) -> {L[0]['listed']}")
    print(f"verdict {verdict}")
    keep = ("origin", "archive", "inst", "site", "filt", "mid", "exptime", "ra", "dec", "sig", "snr", "mag", "shape", "offset", "night",
            "iteration", "zp", "psf_fwhm", "wcs_rms", "nstar", "static", "static_snr", "mag_band", "band", "zp_G", "zp_band")
    out = lambda L: [{k: p.get(k) for k in keep + ("reject",)} for p in L]
    summary = dict(verdict=verdict, trk=trk, arc_days=[arc.days, R["arc"].days], new_nights=len(nights), n_points=len(pts),
                   checks=checks, confirm_rules=CONFIRM, rules=extend.RULES, iterations=R["iterations"], frames_measured=R["frames"],
                   archives=names, listed=len(R["listed"]), elements_helio=orbit.helio_elements(o.x0, o.v0, o.t0) if o else None)
    if "leave_one_out" in R:
        summary["leave_one_out"] = {str(n): z for n, z in R["leave_one_out"].items()}
    _dump(dict(trk=trk, orbit=_odict(o) if o else None, points=out(pts), rejected=out(R["rejected"]), second_pass=sp,
               listed=R["listed"], summary=summary), a.out, a)
    return summary


def cmd_libration(a, cfg):
    from . import dynamics, orbit
    if a.elements:
        t0 = a.epoch
        state = orbit.state_from_elements(*a.elements, t0)
        X = dynamics.clones(state, a.clones)
        name = "elements"
    else:
        trk, obs = _obs(a.obs, a.trk)
        arc = _arc(obs, cfg)
        o = _fit(arc, cfg, backend=a.fit_backend, obs=obs)
        X = dynamics.clones(o.state, a.clones, cov=o.cov) if a.fit_backend == "findorb" else orbit.sample(arc, o, a.clones + 1)
        t0, name = o.t0, trk
    print(f"integrating {len(X)} particles for {a.kyr:g} kyr (Sun + 4 giants" + (", REBOUND WHFast" if a.backend == "rebound" else "") + ")...")
    R = dynamics.libration(t0, X, a.kyr, backend=a.backend)
    s = R["summary"]
    print(f"L4 {s['frac_L4']:.0%}  L5 {s['frac_L5']:.0%}  escaped {s['frac_escaped']:.0%}  other {s['frac_other']:.0%}"
          + (f"; libration centre {s['centre_median']:.1f} deg, amplitude {s['amp_median']:.1f} deg" if s["centre_median"] else "")
          + f" ({s['seconds']:.0f} s)")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        for lr in R["lam_rel"]:
            ax.plot(R["t"] / 1000, lr, lw=0.5)
        ax.set_xlabel("time [kyr]")
        ax.set_ylabel("lambda - lambda_Neptune [deg]")
        fig.savefig(f"{name}_libration.png", dpi=110)
    fr = {k: s[f"frac_{k}"] for k in ("L4", "L5", "escaped", "other")}
    summary = dict(verdict=max(fr, key=fr.get), name=name, particles=s["n"], kyr=s["kyr"], fractions=fr,
                   centre_median_deg=s["centre_median"], amp_median_deg=s["amp_median"], nominal=s["nominal"]["cls"],
                   **({k: s[k] for k in ("backend", "rebound")} if a.backend == "rebound" else {}))
    _dump(dict(name=name, t0_jd_tdb=t0, summary=s, clones=R["clones"], result=summary), a.out, a)
    return summary


def cmd_classify(a, cfg):
    from . import dynamics, external, orbit
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg, backend=a.fit_backend, obs=obs)
    if o is None or o.cov is None:
        raise BadInput(f"{trk}: no orbit with a covariance to draw clones from")
    x = orbit.convert(o.state, o.t0, "ecliptic", "heliocentric")      # the frame of Find_Orb's covariance
    B = np.kron(np.eye(2), orbit.ECL)
    print(f"{trk}: REBOUND MERCURIUS, nominal + {a.clones} clones, {a.myr:g} Myr ...")
    t = time.time()
    run = external.rebound_classes_run(o.t0, x, B @ o.cov @ B.T, a.myr * 1e6, a.clones, infl=a.infl)
    k = dynamics.classify(run)
    amp = [c["amp"] for c in k["clones"] if c["lab"] == k["cls"] and c["amp"] is not None]
    a0 = run["a"][0][np.isfinite(run["a"][0])]
    sa = float(np.diff(np.percentile(a0[1:], [16, 84]))[0] / 2 / a0[0]) if len(a0) > 2 else float("inf")
    verdict = k["cls"]
    if arc.days < 300 or sa > 0.05:                  # one apparition, or a too uncertain: the class means nothing
        verdict = f"not classified ({'single apparition' if arc.days < 300 else 'sigma_a/a > 5%'})"
    summary = dict(verdict=verdict, majority=k["cls"], sigma_a_rel=sa, arc_days=arc.days, trk=trk, agree=k["agree"], secure=k["agree"] >= 0.8, labels=k["labels"], des=k["des"],
                   des_agree=k["des_agree"], libration_amp_deg=float(np.median(amp)) if amp else None, clones=a.clones, myr=a.myr,
                   infl=a.infl, removed=int(np.isfinite(run["t_rm"]).sum()), dE=run["dE"], rebound=run["rebound"], seconds=round(time.time() - t))
    print(f"{verdict}: majority {k['cls']} ({k['agree']:.0%} of {a.clones + 1} orbits{', secure' if summary['secure'] else ''}); "
          f"DES rules: {k['des']} ({k['des_agree']:.0%}); sigma_a/a {sa:.2%}, arc {arc.days:.0f} d")
    _dump(dict(trk=trk, t0_jd_tdb=o.t0, summary=summary, clones=k["clones"]), a.out, a)
    return summary


def cmd_itf(a, cfg):
    from . import itf
    trk, obs = _obs(a.obs, a.trk)
    if not Path(a.itf).exists():
        raise BadInput(f"{a.itf}: no such file (download https://www.minorplanetcenter.net/iau/ITF/itf.txt.gz)")
    Z = itf.load(a.itf, exclude=tuple(x.strip() for x in (a.exclude or "").split(",") if x.strip()))
    r = itf.search(_arc(obs, cfg), Z, a.samples)
    print(f"{trk}: {len(Z['t'])} ITF tracklets, {r['searched']} at times when the cloud is < {itf.CAP:.0f}\", {r['in_cloud']} inside it; "
          f"{r['fits']} joint fits, {len(r['unconverged'])} unconverged; {len(r['hits'])} fit with the arc (controls on the shifted ITF: {r['controls']})")
    for h in r["hits"]:
        print(f"  {h['trk']} {h['stn']} MJD {h['mjd']:.4f} n {h['n']} rms {h['rms']:.3f}\" max {h['res_max']:.2f}\" cloud {h['ext']:.0f}\"")
    summary = dict(verdict="tracklets_to_verify" if r["hits"] else "undecided:unconverged" if r["unconverged"] else "none_found", trk=trk, **r)
    _dump(dict(trk=trk, summary=summary), a.out, a)
    return summary


def cmd_unused(a, cfg):
    from . import archives, orbit, unused
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    if o is None:
        raise BadInput(f"{trk}: no orbit")
    V = a.V if a.V is not None else float(np.median([x["mag"] for x in obs if x.get("mag")] or [22.5])) + 0.3   # TNO V - r
    S = orbit.sample(arc, o, a.clones + 1, "both")
    ex = unused.eligible(S, o.t0, V, [x["mjd"] for x in obs], a.start, a.end, cfg["site"])
    print(f"{trk}: V {V:.2f}, {len(ex)} eligible unused exposures (NSC DR2 era)")
    rows = []
    for x in ex[: a.max_exposures]:
        r = dict(x, **unused.measure(x, archives.cache("unused", "x").parent))
        rows.append(r)
        print(f"  {x['name']} {x['filt']:2s} margin {x['margin']:.2f} ext95 {x['ext95']:.1f}\" -> "
              + (f"S/N {r['snr']:.1f}" if r["status"] == "ok" else r["status"]))
    s = unused.summarize(rows)
    print(f"{s['verdict']}: N {s['n']}, f_det {s['f_det']}, stack S/N {s['stack']}; controls passing {s['controls_pass']} of {s['controls']}")
    summary = dict(s, trk=trk, V=V, eligible=len(ex))
    _dump(dict(trk=trk, summary=summary, rows=[{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for r in rows]), a.out, a)
    return summary


def cmd_identify(a, cfg):
    from astropy.time import Time

    from . import known, orbit
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    if o is None:
        raise BadInput(f"{trk}: no orbit")
    S = orbit.sample(arc, o, a.clones + 1, a.cloud)
    hits = known.screen(S, o.t0, known.sbdb_outer(refresh=a.refresh))
    mjd = Time(a.date or str(np.datetime64("today"))).mjd
    fw = known.forward(S, o.t0, mjd, a.fwd_site, cfg["vet"]["ident_backend"], allow=True)   # the command asks for it
    print(f"{trk}: SBDB screen ({a.clones} clones): {len(hits)} orbit(s) inside the cloud" +
          "".join(f"\n  {h['name']}: {h['ang_deg']:.3f} deg (cloud {h['cloud99_deg']:.3f}), dr {h['dr_au']:.2f} AU, arc {h['arc_days']} d"
                  for h in hits[:10]))
    print(f"forward to {a.date or 'today'}: cloud 99% {fw['ext99_arcsec']:.0f}\"; known inside: " +
          (", ".join(f"{n} ({d:.0f}\")" for n, d, _ in fw["known"][:10]) or "none"))
    verdict = "known_candidates" if hits or fw["known"] else "none_found"
    summary = dict(verdict=verdict, trk=trk, screen=hits, forward=fw, clones=a.clones)
    _dump(dict(trk=trk, summary=summary), a.out, a)
    return summary


def _lov_result(r):
    """A search result without its Orbit object (the hits keep their state, x and v at the arc's t0)."""
    return {k: v for k, v in r.items() if k != "orbit"}


def cmd_lov(a, cfg):
    from astropy.time import Time

    from . import lov
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    try:
        ks = [int(x) for x in a.controls.split(",") if x.strip()]
    except ValueError:
        ks = [0]
    if set(ks) - set(lov.CONTROLS):
        raise BadInput(f"--controls: choose among {','.join(map(str, lov.CONTROLS))} (or '' for none)")
    sig = cfg["orbit"]["sigma"]
    R = lov.run(arc, {"nsc": lambda box, m0, m1: lov.nsc(box, m0, m1, sig)}, Time(a.start).mjd, Time(a.end).mjd,
                [(o["mag"], o["band"]) for o in obs], controls=ks, site=cfg["site"], r_min=cfg["orbit"]["r_min"],
                r_max=cfg["orbit"]["r_max"])
    real = R["real"]
    if real["status"] != "searched":
        raise NoResult("no_bound_orbit", "no bound orbit fits these observations")
    best = next(iter(real["results"]), None)
    ctl = {str(k): dict(n_hits=c.get("n_hits"), n_strong=c.get("n_strong")) for k, c in R["controls"].items()}
    verdict = ("strong" if R["clean"] else "strong_not_clean") if real["n_strong"] else "hit" if real["n_hits"] else "no_hit"
    lv = real["lov"]
    print(f"{trk}: LOV {lv['n_nodes']} nodes, a {lv['a_range'][0]:.0f}-{lv['a_range'][1]:.0f} AU; {real['stage_a'].get('n_cands', 0)} "
          f"candidates, {real['n_hits']} hits, {real['n_strong']} strong; controls " +
          (", ".join(f"k{k} {c['n_hits']}/{c['n_strong']}" for k, c in ctl.items()) or "not run"))
    if best and best["hit"]:
        print(f"  best: {best['new_nights']} new nights {best['new_season_nights']}, rms {best['rms']:.3f}\", "
              f"a {best['elements']['a']:.1f} AU e {best['elements']['e']:.3f} i {best['elements']['i']:.2f} deg")
    for y, s in (R.get("loso") or {}).items():
        print(f"  without season {y}: " + (f"offsets {', '.join(f'{d:.2f}' for d in s['offsets'])}\" (s68 {max(s['s68']):.2f}\") "
                                         f"{'passed' if s['passed'] else 'FAILED'}" if s["passed"] is not None else s["why"]))
    print(f"verdict {verdict}")
    summary = dict(verdict=verdict, trk=trk, lov=lv, H=real["H"], stage_a={k: v for k, v in real["stage_a"].items()},
                   n_hits=real["n_hits"], n_strong=real["n_strong"], controls=ctl, clean=R["clean"],
                   best=best and {k: best[k] for k in ("hit", "strong", "new_nights", "nights", "new_season_nights", "rms", "elements")},
                   loso=R.get("loso"), rules=lov.RULES)
    V = None
    if a.verify and best and best["hit"]:
        V = lov.verify(arc, best["points"], _lov_cutouts, cfg["orbit"]["r_min"], cfg["orbit"]["r_max"], state=(best["x"], best["v"]))
        print(f"  images: {V['verified']} of {len(V['points'])} points verified, {V['failed']} failed (network or calibration: "
              f"re-run), new-season nights {V['new_season_nights']} -> {'confirmed' if V['confirmed'] else 'not confirmed'}")
        summary["verify"] = dict({k: V[k] for k in ("verified", "failed", "new_season_nights", "confirmed")},
                                 points=[{k: q.get(k) for k in ("exposure", "night", "season", "status", "loo_ok", "img_ok", "error")}
                                         for q in V["points"]])
        V = dict(V, orbit=V["orbit"] and _odict(V["orbit"]))
        summary["complete"] = not V["failed"]             # a re-run measures the failed frames again
    _dump(dict(trk=trk, orbit=_odict(real["orbit"]), real=_lov_result(real),
               controls={str(k): _lov_result(c) for k, c in R["controls"].items()}, loso=R.get("loso"), verify=V, summary=summary), a.out, a)
    return summary


def _lov_cutouts(p):
    """Cutouts of a hit point for ``lov.verify``: its DECam CCD from the NOIRLab archive (``archives.noirlab``: net.fetch
    throttling, retries and time limits; CCD lists and cuts cached), around the catalogue row and the prediction."""
    from .archives import cache, noirlab
    if not p["exposure"].startswith("c4d_"):
        return []
    A, D = np.array([p["ra"], p["pred_ra"]]), np.array([p["dec"], p["pred_dec"]])
    e = dict(archive="noirlab", inst="DECam", id=p["exposure"][:17], mjd=p["mid"], exptime=0.0)
    return noirlab.fetch(e, lambda m, site: (A, D), cache("cut", "x").parent)


def cmd_survey_sim(a, cfg):
    """OrbitSift Archival Survey Simulator: a model population through the survey's selection (orbitsift.survey)."""
    import csv
    from . import survey
    rows = list(csv.DictReader(open(a.model)))
    if not rows:
        raise BadInput(f"{a.model}: no rows")
    need = ("a", "e", "inc", "node", "peri", "M", "epoch", "H")
    miss = [k for k in need if k not in rows[0]]
    if miss:
        raise BadInput(f"{a.model}: missing columns {', '.join(miss)} (need {', '.join(need)}; optional frame helio|bary, colour_slope, amp)")
    pop = {k: np.array([float(r[k]) for r in rows]) for k in need + tuple(k for k in ("colour_slope", "amp") if k in rows[0])}
    pop["frame"] = rows[0].get("frame", "helio") or "helio"
    sv = survey.Survey.load(a.data)
    res = sv.simulate(pop, seed=a.seed)
    pipes = list(res["p"])
    with open(a.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["index"] + [f"p_{p}" for p in pipes] + [f"found_{p}" for p in pipes] + (["p_any"] if "p_any" in res else []))
        for i in range(len(rows)):
            w.writerow([i] + [f"{res['p'][p][i]:.4f}" for p in pipes] + [int(res["found"][p][i]) for p in pipes] + ([f"{res['p_any'][i]:.4f}"] if "p_any" in res else []))
    exp = {p: float(res["p"][p].sum()) for p in pipes}
    sd = {p: float(np.sqrt((res["p"][p] * (1 - res["p"][p])).sum())) for p in pipes}
    for p in pipes:
        print(f"{p}: expected found {exp[p]:.1f} +- {sd[p]:.1f} of {len(rows)} (drawn {int(res['found'][p].sum())})")
    return dict(verdict="done", n=len(rows), expected=exp, sd=sd, drawn={p: int(res["found"][p].sum()) for p in pipes},
                expected_any=float(res["p_any"].sum()) if "p_any" in res else None, data=a.data, version=sv.man.get("version"))


def cmd_known_check(a, cfg):
    from . import known
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg, quiet=True)
    files = [known.mpc_file("Distant.txt", a.refresh)] + ([known.mpc_file("MPCORB.DAT.gz", a.refresh)] if a.mpcorb else [])
    C = known.mpc_orbits(files)
    sent = []
    R = known.check(arc, C, o, obs_of=lambda d: sent.append(d) or known.get_obs(d, a.refresh), backend=a.backend, our_obs=obs,
                    rules=dict(known.CHECK, clones=a.clones))
    pairs = [{k: v for k, v in p.items() if k != "k"} for p in R["pairs"]]
    possible = [p["desig"] for p in pairs if "joint" in p and not p["match"]] if a.backend != "findorb" else []   # two-body cannot decide
    verdict = f"known:{R['matches'][0]}" if R["matches"] else (
        "undecided:" + (",".join(R["undecided"]) or "no_joint_fit") if R["status"] == "undecided" else
        f"possible:{possible[0]}" if possible else "none_found")
    print(f"{trk}: {R['n_orbits']} MPC orbits, {R['screened']} pairs screened, {sum(p['link']['linkable'] for p in pairs)} linkable, "
          f"joint fits run {R['fits_run']}, converged {R['fits_converged']}, matches: {', '.join(R['matches']) or 'none'}")
    print(f"verdict {verdict}")
    cat = [dict(file=f.name, downloaded=time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))) for f in files]
    summary = dict(verdict=verdict, trk=trk, catalogue=cat, n_orbits=R["n_orbits"], screened=R["screened"], fits_run=R["fits_run"],
                   fits_converged=R["fits_converged"], undecided=R["undecided"], matches=R["matches"],
                   possible=possible, get_obs_sent=sent, backend=a.backend, pairs=pairs, rules=known.CHECK)
    _dump(dict(trk=trk, orbit=_odict(o), summary=summary), a.out, a)
    return summary


def cmd_extract(a, cfg):
    from . import extract
    for f in (a.image, a.mask):
        if not Path(f).exists():
            raise BadInput(f"{f}: no such file")
    rows, meta = extract.extract(a.image, a.mask, keep_dq7=not a.mask_dq7)
    meta = extract.summarize(rows, meta)
    csv = str(Path(a.out).with_suffix("").with_suffix("")) + ".csv.gz" if a.out.endswith(".json") else a.out + ".csv.gz"
    extract.write_csv(rows, csv)
    f = lambda x, fmt: "-" if x is None else fmt.format(x)
    print(f"{a.image}: {meta['n']} sources, 5-sigma depth {f(meta['depth5'], '{:.2f}')}, FWHM {f(meta['fwhm_med'], '{:.2f}')}\""
          + ("" if np.isfinite(meta["zp"]) else " (no MAGZERO in the header: magnitudes are nan)") + f" -> {csv}")
    summary = dict(verdict="extracted", catalogue=csv, image=a.image, mask=a.mask, **meta)
    _dump(dict(summary=summary, columns=list(extract.COLUMNS)), a.out, a)
    return summary


def cmd_blindcheck(a, cfg):
    from . import blind
    if a.compare:
        if not a.notes:
            raise BadInput("--compare needs --notes (the sealed notes of the blind pass)")
        r = blind.compare(a.notes, a.compare, a.tol)
        for t in r["tracks"][:5]:
            print(f"  {t['field']} {t['status']:5s} {t['utc_mean']}: mean offset {t['mean_dra']:+.2f}\" {t['mean_ddec']:+.2f}\""
                  f" (mean separation {t['mean_sep']:.2f}\", {t['n']} frames)")
        print(f"{r['verdict']}: notes sha256 {r['notes_sha256'][:16]}... sealed {r['sealed_utc']}")
        out = a.output or str(Path(a.notes).with_suffix("")) + "_compare.json"
        _dump(dict(r), out)
        return r
    if not a.fields:
        raise BadInput("blindcheck needs FIELD files or directories (or --compare EPHEM --notes NOTES)")
    par = dict(vmin=a.vmin, vmax=a.vmax, step_px=a.step_px, snr=a.snr, inj_n=a.inject)
    notes = blind.run(a.fields, par)
    out = a.output or "blindcheck_notes.json"
    h = blind.seal(notes, out)
    for t in notes["tracks"]:
        print(f"  {t['field']} {t['utc_mean']} RA {t['ra']:.6f} Dec {t['dec']:+.6f} +-{t['sigma_ra']:.2f}\"/{t['sigma_dec']:.2f}\""
              f" rate {t['rate_ra']:+.2f} {t['rate_dec']:+.2f} \"/h, {t['n_used']}/{t['n_frames']} frames, stack S/N {t['stack_snr']:.1f}")
    print(f"wrote {out}, sealed: sha256 {h} (keep it; open the prediction only now)")
    return dict(verdict="tracks" if notes["tracks"] else "no_tracks", notes=out, sha256=h, n_tracks=len(notes["tracks"]),
                n_weak=len(notes["weak"]), fields=[dict(name=f["name"], completeness=f["completeness"]) for f in notes["fields"]])


def _mjd(date):
    return float((np.datetime64(date) - np.datetime64("1858-11-17")) / np.timedelta64(1, "D"))


def _csv_rows(path):
    import csv
    import gzip
    if not Path(path).exists():
        raise BadInput(f"{path}: no such file")
    with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", newline="") as f:
        return list(csv.DictReader(f))


def cmd_rubin(a, cfg):
    from . import rubin
    t = tiles.tile(*a.tile)
    if (a.adql or not a.diasource) and not (a.start and a.end):
        raise BadInput("--start and --end (UTC dates, YYYY-MM-DD) say which nights are wanted")
    if a.adql:
        q = rubin.adql(t["box"], _mjd(a.start), _mjd(a.end), a.release)
        for k, v in q.items():
            print(f"-- {k}, {a.release}: run it on the RSP TAP service yourself and save the answer as CSV\n{v}\n")
        return dict(verdict="adql", tile=t["id"], release=a.release, queries=q, sent=False)
    if a.diasource:
        T, src = rubin.tile_rows(rubin.table(_csv_rows(a.diasource)), t), "rsp"
        ex = rubin.ccdvisits(_csv_rows(a.detectors)) if a.detectors else rubin.exposures(T)
    else:
        T, src = rubin.alerts(t, a.start, a.end, a.broker), a.broker
        ex = rubin.exposures(T)
    rows = rubin.orphans(T, known=a.known, min_reliability=a.min_reliability)
    f_rows, f_ex = rubin.write(a.outdir, t["id"], rows, ex)
    nights = {int(np.floor(float(r["mjd"]) - 0.5)) for r in rows}
    print(f"{t['id']} ({src}): {len(T['ra'])} DiaSources in the tile box, {len(rows)} single-night detections on {len(nights)} nights, "
          f"{len(ex['name'])} detector exposures -> {f_rows}, {f_ex} (site {rubin.SITE})")
    s = dict(verdict="written" if rows else "no_rows", tile=t["id"], source=src, sources=len(T["ra"]), detections=len(rows),
             nights=len(nights), exposures=len(ex["name"]), rows=str(f_rows), exposure_table=str(f_ex), site=rubin.SITE)
    _dump(dict(summary=s), a.out, a)
    return s


def cmd_seeds(a, cfg):
    from . import multiyear
    for f in (a.rows, a.exposures):
        if not Path(f).exists():
            raise BadInput(f"{f}: no such file or directory")
    if any(v != int(v) for v in a.region) or a.region[0] >= a.region[1] or a.region[2] >= a.region[3]:
        raise BadInput("--region: whole degrees RA0 < RA1, DEC0 < DEC1")
    par = {}
    for kv in a.par or ():
        k, _, v = kv.partition("=")
        if k not in multiyear.dense.PAR:
            raise BadInput(f"--par {kv}: unknown seed parameter (see dense.PAR)")
        par[k] = float(v)
    site = multiyear.ctio if a.observer == "ctio" else (a.site or cfg.get("site") or "W84")
    try:
        multiyear.growth.control_seed(a.control)
    except ValueError as e:
        raise BadInput(f"--control: {e}") from None
    summ = multiyear.run(a.rows, a.exposures, tuple(int(v) for v in a.region), a.outdir, a.boxes, tuple(a.origin) if a.origin else None,
                         site, a.catalogue, a.force, control=a.control, **par)
    if not summ["units"]:
        raise NoResult("no_tiles", f"no tile file of the region in {a.rows} (expected <tile>.csv.gz, e.g. 026+00.csv.gz)")
    print(f"{summ['units']} seed tables ({summ['computed']} computed, {summ['seeds']} seeds) -> {a.outdir}"
          + (f"; tile files missing: {', '.join(summ['missing_tiles'])}" if summ["missing_tiles"] else ""))
    res = dict(verdict="seeded", outdir=a.outdir, observer=a.observer, control=a.control or "real", par=par, **summ)
    _dump(res, a.out, a)
    return res


def cmd_grow(a, cfg):
    from . import growth, multiyear
    for f in [*a.seeds, *a.catalogue, a.kernel]:
        if not Path(f).exists():
            raise BadInput(f"{f}: no such file or directory")
    try:
        growth.control_seed(a.control)
        pre = growth.preset(a.preset) if a.preset else None
    except ValueError as e:
        raise BadInput(str(e)) from None
    par = dict(pre["rule"]["growth"], **{k: pre["rule"]["final"][k] for k in growth.FINAL}) if pre else {}
    for kv in a.par or ():
        k, _, v = kv.partition("=")
        if k not in growth.PAR and k not in growth.FINAL:
            raise BadInput(f"--par {kv}: unknown growth parameter (see growth.PAR, growth.FINAL)")
        par[k] = float(v)
    tables = multiyear.seed_tables(*a.seeds)
    if not tables:
        raise NoResult("no_seeds", f"no seed table in {', '.join(a.seeds)} (expected tiles/*.npz, b20/*.npz ... from 'orbitsift seeds')")
    modes = {t["stat"].get("control", "real") for _, t in tables}
    if modes != {a.control or "real"}:
        raise BadInput(f"seed tables of mode {sorted(modes)} but --control {a.control or 'real'}: seed the control with 'seeds --control'")
    cat = multiyear.join_catalogues([dict(np.load(f)) for f in a.catalogue])
    t0 = time.time()
    res = growth.grow(cat, [t for _, t in tables], growth.earth_table(a.kernel), par, a.control, a.threads)
    n = len(res["cands"])
    print(f"{len(tables)} seed tables, {res['nseeds']} seeds ({res['missing']} with a row not in the catalogue), "
          f"{len(cat['key'])} catalogue rows: {res['nraw']} sets, {n} candidates after the final rule ({time.time() - t0:.0f} s)")
    res.update(verdict="grown" if n else "no_candidates", preset=pre and dict(name=pre["name"], rule_sha256=pre["rule_sha256"]),
               seeds=a.seeds, catalogue=a.catalogue, tables=len(tables))
    _dump(res, a.output or f"cand_{a.control or 'real'}.json", a)
    return res


def cmd_recover(a, cfg):
    from . import growth, known, multiyear, recover
    if a.self_test:
        if not a.kernel or not Path(a.kernel).exists():
            raise BadInput("--self-test needs --kernel (a DE440s .bsp)")
        rs = recover.selftest(growth.earth_table(a.kernel, *recover.EARTH_SPAN), a.threads)
        for r in rs:
            print(f"{r['mode']}: {r['rows']} rows, {r['sets']} sets, largest set {r['largest_ours']} catalogue rows "
                  f"({r['largest_true']} true), most nights {r['max_nights']}, fit4 {r['fit4']}: {'OK' if r['ok'] else 'FAILED'}")
        res = dict(verdict="self_test_ok" if all(r["ok"] for r in rs) else "not_ok", runs=rs)
        _dump(res, a.output or "recover_selftest.json", a)
        return res
    if not a.designation and not a.astrometry:
        raise BadInput("give a designation (its published rows come from MPC get-obs) or --astrometry FILE")
    rows = json.load(open(a.astrometry)) if a.astrometry else known.get_obs(a.designation)
    o = recover.published(rows)
    key = a.designation or Path(a.astrometry).stem
    if len(o["mjd"]) < 4 or len(set(np.floor(o["mjd"] - 0.5))) < 2:
        raise NoResult("not_searchable", f"{key}: {len(o['mjd'])} usable published rows; a seed needs >= 4 rows on >= 2 nights")
    if a.plan:
        t = recover.corridor_tiles(o, a.plan[0], a.plan[1], a.margin)
        print(f"{len(t)} tiles within {a.margin} deg of the nominal track, MJD {a.plan[0]:.0f}-{a.plan[1]:.0f}: "
              + " ".join(multiyear.tile_name(x) for x in t))
        res = dict(verdict="planned", key=key, tiles=[multiyear.tile_name(x) for x in t], margin=a.margin, mjd=a.plan)
        _dump(res, a.output or f"recover_plan_{key.replace(' ', '_')}.json", a)
        return res
    for f in [*(a.catalogue or ()), a.kernel]:
        if not f or not Path(f).exists():
            raise BadInput(f"{f}: no such file or directory (--catalogue and --kernel are needed)")
    try:
        growth.control_seed(a.control)
        pre = recover.preset()
    except ValueError as e:
        raise BadInput(str(e)) from None
    par = dict(pre["rule"]["growth"])
    for kv in a.par or ():
        k, _, v = kv.partition("=")
        if k not in growth.PAR:
            raise BadInput(f"--par {kv}: unknown growth parameter (see growth.PAR)")
        par[k] = float(v)
    r, dl = recover.distances(o)
    s = recover.seed(o, r, dl, key=key, H=a.H)
    cat = multiyear.join_catalogues([dict(np.load(f)) for f in a.catalogue])
    t0 = time.time()
    res = recover.search(cat, [s], growth.earth_table(a.kernel, *recover.EARTH_SPAN), par, a.control, a.threads)
    dec = recover.decide(res, pre["rule"]["decision"])
    best = dec[0] if dec else None
    verdict = {"proposal": "recovered", "hint": "hint", "ambiguous": "ambiguous"}.get(best and best["kind"], "not_recovered")
    print(f"{key}: seed {s['nrows']} rows on {s['nights']} nights over {s['arc']:.1f} d; {len(cat['key'])} catalogue rows; "
          f"{len(res['sets'])} sets ({time.time() - t0:.1f} s): " + (f"{verdict}, {best['n']} catalogue nights, dchi {best['dchi']:.3f}, "
          f"P* {best['pstar']:.2e} ({best['T']} trials), r {best['r_au']:.2f} au" if best else verdict))
    out = dict(verdict=verdict, key=key, control=a.control or "real", preset=dict(name=pre["name"], rule_sha256=pre["rule_sha256"]),
               seed={k: s[k] for k in ("nrows", "nights", "arc", "t0", "t1", "V", "g0", "stn")}, decision=dec, sets=len(res["sets"]),
               stat=res["stat"], rows=res["rows"], catalogue=a.catalogue)
    if best and not a.control:
        out["orbit"] = recover.orbit_change(o, best["det"])
        b, f = out["orbit"]["before"], out["orbit"]["after"]
        if b and f:
            print(f"internal orbit: sigma(a) {b['sigma_a']:.4g} -> {f['sigma_a']:.4g} au, arc {b['arc_days']} -> {f['arc_days']} d, rms {f['rms']}\"")
    if (res["stat"].get("capskip") or res["stat"].get("capc")) and not best:
        print("note: some nights were skipped for the size of the corridor (stat capskip / capc)")
    _dump(out, a.output or f"recover_{key.replace(' ', '_')}_{a.control or 'real'}.json", a)
    return out


def cmd_export(a, cfg):
    c = cfg["ades"]
    submitter = a.submitter or c["submitter"]
    observers = [x.strip() for x in a.observers.split(",")] if a.observers else c["observers"]
    measurers = [x.strip() for x in a.measurers.split(",")] if a.measurers else (c["measurers"] or None)
    doc = json.load(open(a.input))
    tel = dict(design=c["design"], aperture=c["aperture"], detector=c["detector"])
    blocks, tracks, pre = [], {}, []
    if "links" in doc:
        sel = [int(x) for x in a.links.split(",")] if a.links else [k for k, l in enumerate(doc["links"]) if l.get("vet", {}).get("survives")]
        if not sel:
            raise NoResult("no_links_to_export", "no surviving links to export (choose some with --links)")
        cat = ades.AST_CAT["nsc"]
        by_stn = {}
        if doc.get("tables"):                    # link --rows: the rows are the measurements, nothing is fetched
            from .multiyear import read_rows
            byid = {r["id"]: r for r in read_rows(doc["tables"]["rows"])}
            cat, stn, rows = a.astcat or "Gaia3", doc["site"], []
            for n, k in enumerate(sel, a.first):
                trk = f"{c['trksub_prefix']}{n:04d}"
                for r in (byid[i] for i in doc["links"][k]["ids"]):
                    band, col = next((b, v) for b, v in catalog.MAG_COLUMNS.items() if r.get(v))
                    num = lambda key, default: float(r[key]) if r.get(key) else default
                    rows.append(ades.row(trk, num("mid", float(r["mjd"])), float(r["ra"]), float(r["dec"]), max(num("raerr", 0.1), 0.05),
                                         max(num("decerr", 0.1), 0.05), float(r[col]), num("magerr", 0.1), (r.get("band") or band).lower(), stn, cat))
                print(f"{trk} = link {k}")
                tracks[trk] = dict(link=k)
            comment = c["comment"] or [f"Positions and magnitudes from the detection table {Path(doc['tables']['rows']).name} "
                                       "(docs/RUBIN.md); obsTime = mid-exposure UTC."]
            blocks.append((ades.header(submitter, observers, measurers, stn, comment=comment,
                                       **dict(tel, aperture={"X05": 8.4}.get(stn, tel["aperture"]))), rows))
            sel = []
        for n, k in enumerate(sel, a.first):
            l = doc["links"][k]
            trk = f"{c['trksub_prefix']}{n:04d}"
            meas = catalog.measurements(l["ids"], a.allow_ids)
            et = catalog.exptimes([m["exposure"] for m in meas])
            for m in meas:
                stn = catalog.STATIONS.get(m["exposure"][:3], doc["site"])
                mid = float(m["mjd"]) + et[m["exposure"]] / 2 / 86400       # NSC mjd = exposure start
                by_stn.setdefault(stn, []).append(ades.row(
                    trk, mid, float(m["ra"]), float(m["dec"]), max(float(m["raerr"]), 0.05), max(float(m["decerr"]), 0.05),
                    float(m["mag_auto"]), float(m["magerr_auto"]), m["filter"].lower(), stn, cat))
            print(f"{trk} = link {k}")
            tracks[trk] = dict(link=k)
        inst = {"W84": "DECam (CTIO Blanco 4m)", "695": "Mosaic3 (Kitt Peak Mayall 4m)", "V00": "90Prime (Kitt Peak Bok 2.3m)"}
        for stn, rows in by_stn.items():
            comment = c["comment"] or [f"Archival {inst.get(stn, '')} images. Positions and magnitudes from the NOIRLab Source "
                                       "Catalog DR2 (Gaia DR2 astrometric reference); obsTime = mid-exposure UTC."]
            if stn != "W84" and not c["comment"]:
                tel = dict(tel, aperture={"695": 4.0, "V00": 2.3}.get(stn, tel["aperture"]))
            blocks.append((ades.header(submitter, observers, measurers, stn, comment=comment, **tel), rows))
    elif "measurements" in doc:
        acc = [m for m in doc["measurements"] if m.get("accepted")]
        if not acc:
            raise NoResult("no_measurements_to_export", "no accepted measurements (set \"accepted\": true on the ones to export)")
        cat = ades.AST_CAT["forced"]
        tracks[doc["trk"]] = dict(forced=len(acc))
        groups = {}
        for m in acc:
            obsr = tuple(observers) if observers else tuple(sorted({ades.initials(x) for x in (m.get("observer") or "").split(",") if x.strip()}))
            groups.setdefault(obsr, []).append(m)
        for obsr, ms in groups.items():
            props = sorted({str(m.get("propid")) for m in ms})
            comment = c["comment"] or [f"Archival DECam (CTIO Blanco 4m) images, NOIRLab programme(s) {', '.join(props)}.",
                                       "Positions from forced PSF centroids on DECam Community Pipeline images at positions "
                                       "predicted from the orbit, tied to Gaia DR3 stars; obsTime = mid-exposure UTC."]
            rows = [ades.row(doc["trk"], m["mid"], m["ra"], m["dec"], max(0.10, float(np.hypot(m["sx"], 0.05))),
                             max(0.10, float(np.hypot(m["sy"], 0.05))), m["mag"], float(np.hypot(m["magerr"], 0.10)),
                             m["filt"], cfg["site"], cat) for m in ms]
            blocks.append((ades.header(submitter, list(obsr), measurers, cfg["site"], comment=comment, **tel), rows))
    elif "points" in doc and "second_pass" in doc:     # extend: its accepted points, minus those its own checks failed
        cat, trk = ades.AST_CAT["extend"], doc["trk"]
        sp = {(s["origin"], round(s["mid"], 6)): s["ok"] for s in doc["second_pass"]}
        loo = (doc.get("summary") or {}).get("leave_one_out") or {}
        by_inst, skipped = {}, []
        for p in doc["points"]:
            why = ("second forced pass failed" if sp.get((p["origin"], round(p["mid"], 6))) is False else
                   "its night failed leave-one-night-out" if (loo.get(str(p["night"])) or {}).get("passed") is False else
                   f"no MPC station for instrument {p['inst']!r} (ades.ARCHIVAL)" if p["inst"] not in ades.ARCHIVAL else None)
            if why:
                skipped.append(dict(origin=p["origin"], mid=p["mid"], why=why))
                pre.append(dict(code="point_skipped", trk=trk, message=f"{trk}: {p['origin']} not exported: {why}"))
                continue
            if p.get("static") == "untested":
                pre.append(dict(code="static_untested", trk=trk, message=f"{trk}: {p['origin']}: no other night covers its "
                                "position, so the static-source test did not run; look at the image"))
            stn = ades.station(p["inst"], p["mid"])
            err = max(0.10, float(np.hypot(p["sig"], 0.05)))
            m, b = (p["mag_band"], p["band"]) if p.get("mag_band") is not None else (p["mag"], "G")   # band of the exposure, else Gaia G
            by_inst.setdefault((p["inst"], stn), []).append((p, ades.row(trk, p["mid"], p["ra"], p["dec"], err, err, m,
                                                           m and float(np.hypot(1.0857 / p["snr"], 0.10)), b, stn, cat)))
        if not by_inst:
            raise NoResult("no_points_to_export", f"no extend points to export ({len(skipped)} skipped)")
        verdict = (doc.get("summary") or {}).get("verdict", "")
        if verdict != "consistent":
            pre.append(dict(code="not_consistent", trk=trk, message=f"{trk}: the extend verdict is {verdict!r}, not 'consistent'"))
        tracks[trk] = dict(extend=sum(len(v) for v in by_inst.values()), skipped=skipped)
        for (inst, stn), prs in by_inst.items():           # one block per instrument and station (aperture)
            _, ap, name = ades.ARCHIVAL[inst]
            comment = c["comment"] or [f"Archival {name} images ({', '.join(sorted({p['archive'] for p, _ in prs}))} archive).",
                                       "Positions from PSF fits on the stack-detected track (orbitsift extend), tied to Gaia DR3 "
                                       "stars; magnitudes in the exposure's band from Gaia DR3 G/BP/RP (Gaia G where the band has no "
                                       "transformation); obsTime = mid-exposure UTC."]
            blocks.append((ades.header(submitter, observers, measurers, stn, comment=comment, **dict(tel, aperture=ap)),
                           [r for _, r in prs]))
    else:
        raise BadInput(f"{a.input}: not a vet, forced or extend output file")
    ades.write(a.output, blocks)
    print(f"wrote {a.output}: {sum(len(r) for _, r in blocks)} observations in {len(blocks)} block(s)")
    warnings = pre + ades.lint(a.output, cat)
    for w in warnings:
        print(f"warning: {w['message']}")
    answer = None
    if a.validate:
        answer = ades.validate(a.output, a.email or c["email"], a.obj_type)
        print(answer)
    print("Review the file before submitting it yourself (see README, 'Reporting to the MPC').")
    return dict(verdict="written", output=a.output, observations=sum(len(r) for _, r in blocks), blocks=len(blocks),
                tracks=tracks, astcat=cat, warnings=warnings, validation=answer, submitted=False)


def cmd_run(a, cfg):
    out = Path(a.outdir)
    tid = tiles.tile(*a.tile)["id"]
    a.links = str(out / f"{tid}_links.json")
    doc = cmd_link(a, cfg, a.links)
    return cmd_vet(a, cfg, doc, str(out / f"{tid}_vet.json"))


def cmd_plugins(a, cfg, core=()):
    rep = plugins.report()
    for r in rep:
        if r["group"] == "commands" and r["name"] in core and r["status"] == "ok":
            r.update(status="conflict", reason="a core command has this name")
    if not rep:
        print("no plugins installed (entry point groups: " + ", ".join(f"orbitsift.{g}" for g in plugins.GROUPS) + ")")
    for r in rep:
        print(f"{r['group']:9s} {r['name']:20s} {r['dist'] or '?'} {r['version'] or ''}  {r['status']}"
              + (f": {r['reason']}" if r["reason"] else ""))
    return dict(verdict="listed", api_version=plugins.API_VERSION, groups=list(plugins.GROUPS), plugins=rep)


def cmd_export_plugin(a, cfg):
    ex = plugins.get("exporters").get(a.format)
    if ex is None:
        raise BadInput(f"no working exporter plugin '{a.format}' (see orbitsift plugins; ADES is 'export-ades')")
    doc = json.load(open(a.input))
    res = dict(ex.export(doc, a.output, cfg) or {})
    res.setdefault("verdict", "written")
    res.setdefault("output", a.output)
    res["submitted"] = False
    print(f"wrote {a.output} ({a.format})")
    return res


# ---- dry runs: what a command would fetch and compute ----

TAP_S = (20, 200)          # one Data Lab TAP tile query [s]
TILE_MB = 2.0              # gzipped single-night objects of a tile (0.5-10 MB)
CCD_MB = 32.0
IDENT_SERVICE = {"jpl": "jpl_sb_ident", "skybot": "imcce_skybot"}


def _plan(items, compute, seconds=(0.0, 0.0), **extra):
    todo = [i for i in items if not i["cached"]]
    lo = seconds[0] + sum(i.get("s", (0, 0))[0] for i in todo)
    hi = seconds[1] + sum(i.get("s", (0, 0))[1] for i in todo)
    for i in items:
        i.pop("s", None)
    return dict(verdict="dry_run", fetch=items, queries=sum(i.get("n", 1) or 0 for i in todo),
                download_mb=round(sum(i.get("mb", 0) for i in todo), 1), est_seconds=[round(lo), round(hi)], compute=compute, **extra)


def _tap_items(box, tag, t=None, blocks=1, near=False):
    if near or (blocks > 1 and t):               # near / cross-tile: every tile of the data area, exposures around it
        ts, m = (_near_core(box, t)[2], 1.6 + NEAR_MARGIN) if near else (tiles.block(t, blocks), 1.6 + blocks // 2)
        box = _near_core(box, t)[0] if near else box
        return [dict(service="datalab_tap", what=f"single-night objects {x['id']}", cached=catalog.cache_path(catalog.orphans_name(
                    x["box"])).exists(), mb=TILE_MB, s=TAP_S) for x in ts] + [
                dict(service="datalab_tap", what=f"DECam exposures around {tag} +{m - 1.6:g} deg", mb=0.5, s=(5, 60),
                     cached=catalog.cache_path(catalog.exposures_name(box, m)).exists())]
    return [dict(service="datalab_tap", what=f"single-night objects {tag}", cached=catalog.cache_path(catalog.orphans_name(box)).exists(),
                 mb=TILE_MB, s=TAP_S),
            dict(service="datalab_tap", what=f"DECam exposures around {tag}", cached=catalog.cache_path(catalog.exposures_name(box)).exists(),
                 mb=0.2, s=(5, 60))]


def _vet_items(a, cfg, n_det, n_links):
    items = []
    if not a.no_static:
        items.append(dict(service="datalab_tap", what="static check: 1 query per detection of links that pass the local "
                          "vetoes (upper bound)", cached=False, n=n_det, s=(0.5 * n_det, 5 * n_det)))
    if a.ident:
        jpl = cfg["vet"]["ident_backend"] == "jpl"
        items.append(dict(service=IDENT_SERVICE[cfg["vet"]["ident_backend"]], what="known-object lookup per survivor (upper bound)",
                          cached=False, n=n_links, s=(10 * n_links, 600 * n_links) if jpl else (2 * n_links, 30 * n_links)))
    return items


def dry_fetch(a, cfg):
    box, _, tag = _region(a)
    return _plan(_tap_items(box, tag), "none")


def dry_link(a, cfg):
    box, t, tag = _region(a)
    items = [] if getattr(a, "source", None) else _tap_items(box, tag, t, a.blocks, a.near)
    return _plan(items, "linking: 1-20 s per tile", (1, 20))


def dry_run(a, cfg):
    box, t, tag = _region(a)
    items = _tap_items(box, tag, t, a.blocks, a.near) + [dict(service="datalab_tap", cached=False, n=None,
                                         what="static check: 1 query per detection of each link that passes the local "
                                              "vetoes (typically 0-40 per tile)")]
    if a.ident:
        items.append(dict(service=IDENT_SERVICE[cfg["vet"]["ident_backend"]], what="known-object lookup per survivor "
                          "(typically 0-2)", cached=False, n=None))
    return _plan(items, "linking + local vetoes + Kepler test: 2-30 s", (2, 30))


def dry_vet(a, cfg):
    doc = json.load(open(a.links))
    n_det = sum(len(l["det"]) for l in doc["links"])
    items = _tap_items(doc["box"], (doc.get("tile") or {}).get("id") or "box", doc.get("tile"), doc.get("blocks", 1),
                       doc["params"].get("near", False)) + _vet_items(a, cfg, n_det, len(doc["links"]))
    return _plan(items, f"local vetoes and Kepler test on {len(doc['links'])} links: 1-10 s", (1, 10))


def dry_fit(a, cfg):
    trk, obs = _obs(a.obs, a.trk)
    return _plan([], f"orbit fit of {len(obs)} observations of {trk}" + (f" + {a.samples} samples" if a.samples else "")
                 + ": 1-30 s, no network", (1, 30))


def _cloud(a, cfg):
    from . import orbit
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg, quiet=True)
    return trk, obs, arc, o, orbit.sample(arc, o, a.samples)


def dry_precover(a, cfg):
    from . import precovery
    trk, obs, arc, o, S = _cloud(a, cfg)
    box = precovery.track_box(S, arc.t0, site=cfg["site"])
    name = catalog.exposures_name(box, 0.0)
    items = [dict(service="datalab_tap", what="DECam exposures along the track", cached=catalog.cache_path(name).exists(),
                  mb=1.0, s=(10, 120))]
    if not items[0]["cached"]:
        items.append(dict(service="datalab_tap", what=f"up to {a.max_tiles} catalogue tiles in the orbit cloud (known after "
                          "the exposure query)", cached=False, n=a.max_tiles, mb=TILE_MB * a.max_tiles,
                          s=(TAP_S[0] * a.max_tiles, TAP_S[1] * a.max_tiles)))
        return _plan(items, "orbit fit and samples (done), cloud search: seconds", (1, 30), trk=trk)
    P = precovery.plan(arc, S, _mags(obs), cfg["site"], cfg["precovery"]["min_p"], ex=catalog.exposures(box, margin=0.0))
    for t, w in P["todo"][:a.max_tiles]:
        items.append(dict(service="datalab_tap", what=f"tile {t['id']} (expected detections {w:.2f})",
                          cached=catalog.cache_path(catalog.orphans_name(t["box"])).exists(), mb=TILE_MB, s=TAP_S))
    return _plan(items, f"{len(P['sel'])} exposures searched, refits of the candidates: 1-60 s", (1, 60), trk=trk,
                 tiles_in_cloud=len(P["todo"]), expected_detections=float(P["p"][P["sel"]].sum()))


def dry_forced(a, cfg):
    from astropy.time import Time

    from . import images
    trk, obs, arc, o, S = _cloud(a, cfg)
    f = cfg["forced"]
    start, end = Time(a.start or f["start"]).mjd, Time(_forced_end(a, cfg)).mjd
    Q = images.target_queries(S, o.t0, start, end, a.max_ext or f["max_ext"], cfg["site"])
    items = [dict(service="noirlab_archive", what=f"CCD search around {Time(m, format='mjd').iso[:10]}",
                  cached=images.archive_path(ra, dec, 0.6).exists(), mb=1.0, s=(5, 120)) for m, ra, dec in Q]
    extra = dict(trk=trk, archive_searches=len(Q))
    if all(i["cached"] for i in items):
        T = images.ccd_targets(S, o.t0, start, end, a.max_ext or f["max_ext"], cfg["site"])
        ddir = Path(a.download_dir) if a.download_dir else config.cache_dir() / "ccd"
        for h in T:
            items.append(dict(service="noirlab_archive", what=f"CCD {h['archive_filename'].split('/')[-1]} hdu {h['hdu_idx']}",
                              cached=images.ccd_path(h, ddir).exists(), mb=CCD_MB, s=(5, 60)))
        n_gaia = math.ceil(len(T) / 40)
        items.append(dict(service="gaia_tap", what="Gaia DR3 stars of the CCDs", cached=not T, n=n_gaia, s=(30 * n_gaia, 300 * n_gaia)))
        extra["ccds"] = len(T)
    else:
        extra["ccds"] = None                          # known after the archive searches
    return _plan(items, "orbit fit and samples (done), forced photometry: ~1 s per CCD", (1, 10), **extra)


def dry_extend(a, cfg):
    from . import archives, extend
    trk, obs, arc, o, S = _cloud(a, cfg)
    epoch, els = extend.clone_elements(S, o.t0, a.ssois_clones)
    end = a.end or str(np.datetime64("today"))
    note = "" if a.allow_ssois else " (sends the elements: refused without --allow-ssois)"
    items = [] if a.exposures else [dict(service="cadc_ssois", what=f"SSOIS orbel search, clone {k} (elements only){note}",
                                         cached=archives.ssois_query(el, epoch, a.start, end)[1].exists(), s=(20, 120))
                                    for k, el in enumerate(els)]
    items.append(dict(service="archives", what=f"images of up to {a.max_exposures} exposures per iteration (known after the "
                      f"{'local exposure tables' if a.exposures else 'SSOIS search'}; CCDs and files by ID, CADC/PS1 cutouts "
                      "only with --allow-cutouts)", cached=False, n=None))
    return _plan(items, f"{a.samples} clones, stack + PSF fits: ~2 s per CCD, up to {a.max_iter} iterations", (10, 60), trk=trk)


def dry_libration(a, cfg):
    n = a.clones + 1
    s = a.kyr * (0.24 + 0.027 * n)                    # measured on a laptop core, DOP853 rtol 1e-10
    return _plan([], f"N-body integration of {n} particles for {a.kyr:g} kyr, no network", (0.5 * s, 3 * s))


def dry_seeds(a, cfg):
    return _plan([], "local tile files and exposure table only: load, reduce, seed every tile and box; no network", (5, 3600))


def dry_itf(a, cfg):
    return _plan([], "parse the ITF once (minutes), then the clone cloud against every tracklet; no network", (10, 600))


def dry_unused(a, cfg):
    return _plan([dict(service="datalab_tap", what="DECam exposure tables along the track (cached per tile)", cached=False, mb=0.2, s=(5, 60)),
                  dict(service="noirlab_archive", what=f"up to {a.max_exposures} CCDs, cut and kept small", cached=False,
                       n=a.max_exposures, mb=CCD_MB * a.max_exposures, s=(30 * a.max_exposures, 120 * a.max_exposures))],
                 "forced S/N at the prediction and 32 controls per exposure", (1, 60))


def dry_identify(a, cfg):
    return _plan([dict(service="jpl_sbdb", what="SBDB TNO + Centaur orbits (once, cached)", cached=False, mb=3, s=(5, 60)),
                  dict(service="jpl_sb_ident", what="forward check, second pass", cached=False, s=(10, 600))],
                 f"{a.clones + 1} orbits against ~9400 SBDB orbits", (5, 30))


def dry_lov(a, cfg):
    from astropy.time import Time

    from . import lov
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg, quiet=True)
    T = lov._tiles(lov.LOV(arc, o), Time(a.start).mjd, Time(a.end).mjd, cfg["site"])
    items = []
    for t in T.values():
        items += [dict(service="datalab_tap", what=f"single-night objects {t['id']}", mb=TILE_MB, s=TAP_S,
                       cached=catalog.cache_path(catalog.orphans_name(t["box"])).exists()),
                  dict(service="datalab_tap", what=f"DECam exposures around {t['id']}", mb=0.2, s=(5, 60),
                       cached=catalog.cache_path(catalog.exposures_name(t["box"])).exists())]
    n = len([k for k in a.controls.split(",") if k.strip()])
    if n:
        items.append(dict(service="datalab_tap", what=f"tiles of {n} control(s), 3-6 deg away (about as many per control)",
                          cached=False, n=None))
    if a.verify:
        items.append(dict(service="noirlab_archive", what="CCD search and download (~32 MB) per point of the best hit, if any; "
                          "Gaia DR3 and LS DR10 of each cutout", cached=False, n=None, s=(10, 120)))
    return _plan(items, f"LOV of {trk} ({len(T)} tiles), stage A/B on the real arc and {n} control(s): seconds to minutes",
                 (5, 300), trk=trk, tiles=len(T))


def dry_known_check(a, cfg):
    from . import config
    trk, _ = _obs(a.obs, a.trk)
    fresh = lambda n: not a.refresh and (config.cache_dir() / "known" / n).exists() and \
        time.time() - (config.cache_dir() / "known" / n).stat().st_mtime < 86400
    items = [dict(service="mpc", what="Distant.txt (bulk orbits, once a day)", cached=fresh("Distant.txt"), mb=2, s=(2, 30))]
    if a.mpcorb:
        items.append(dict(service="mpc", what="MPCORB.DAT.gz (bulk orbits, once a day)", cached=fresh("MPCORB.DAT.gz"), mb=80, s=(30, 600)))
    items.append(dict(service="mpc_get_obs", what="published astrometry by designation, one per screened pair",
                      cached=False, n=None, s=(2, 60)))
    return _plan(items, f"orbit fit of {trk}, screen of every MPC orbit at its own dates, local linkage: seconds; nothing about "
                 "the object is sent", (2, 30), trk=trk)


def dry_rubin(a, cfg):
    from . import rubin
    t = tiles.tile(*a.tile)
    if a.adql or a.diasource:
        return _plan([], "the ADQL text, nothing is sent" if a.adql else "the saved RSP tables are converted, no network")
    hit = (config.cache_dir() / "rubin" / f"{a.broker}_{t['id']}_{a.start}_{a.end}.csv.gz").exists()
    return _plan([dict(service=a.broker, what=f"alerts within {rubin.CONE} deg of the centre of tile {t['id']}, first seen {a.start} "
                       f"to {a.end}", cached=hit, mb=0.3, s=(5, 120)),
                  dict(service=a.broker, what="every source of the tile's single-night objects that have several (their public "
                       "ids, 100 per request; usually 1 request)", cached=hit, mb=0.01, s=(2, 60))],
                 "the standard rows and the exposure table: seconds", (1, 5))


def dry_extract(a, cfg):
    return _plan([], "source extraction: ~1 s per CCD, no network", (1, 120))


def dry_classify(a, cfg):
    s = 0.32 * a.myr * (a.clones + 1)                 # measured: Pluto, 11 orbits, 2 Myr, 7 s on a laptop core
    return _plan([dict(service="naif", what="JPL DE440s kernel (once, <cache>/de440s.bsp)", cached=False, mb=32, s=(5, 60))],
                 f"REBOUND run of {a.clones + 1} orbits for {a.myr:g} Myr and the class test", (0.5 * s, 5 * s))


def dry_export(a, cfg):
    doc = json.load(open(a.input))
    items = []
    if "links" in doc and not doc.get("tables"):
        sel = [int(x) for x in a.links.split(",")] if a.links else [k for k, l in enumerate(doc["links"]) if l.get("vet", {}).get("survives")]
        n = sum(math.ceil(len(doc["links"][k]["ids"]) / 200) for k in sel)
        items.append(dict(service="datalab_tap", what=f"measurements and exposure times of {len(sel)} links" +
                          ("" if a.allow_ids else " (names the links' NSC object ids: refused without --allow-ids)"), cached=False,
                          n=2 * n, s=(5 * n, 60 * n)))
    if a.validate:
        items.append(dict(service="mpc_validator", what="validation only (nothing is submitted)", cached=False, s=(2, 60)))
    return _plan(items, f"write {a.output}", submitted=False)


DRY = {"fetch": dry_fetch, "link": dry_link, "vet": dry_vet, "run": dry_run, "fit": dry_fit, "precover": dry_precover,
       "forced": dry_forced, "extend": dry_extend, "libration": dry_libration, "classify": dry_classify, "extract": dry_extract, "identify": dry_identify, "lov": dry_lov, "known-check": dry_known_check, "unused": dry_unused, "itf": dry_itf, "export-ades": dry_export,
       "seeds": dry_seeds, "rubin": dry_rubin}


# ---- confirm: an independent image test of a candidate (confirm.py); exposures: local exposure tables (expindex.py) ----
def _confirm_tracks(a):
    """-> {track: det} from an ADES PSV (V = mag - colour(band)) or a link file (--links K,...)."""
    from . import confirm as cf
    if a.links:
        doc = json.loads(Path(a.obs).read_text())
        L = {str(x.get("name", k)): x for k, x in enumerate(doc.get("links", doc) if isinstance(doc, dict) else doc)}
        want = a.links.split(",")
        miss = [k for k in want if k not in L]
        if miss:
            raise BadInput(f"{a.obs}: no link {', '.join(miss)}")
        return {k: L[k]["det"] for k in want}
    obs = ades.read(a.obs)
    if not a.all:
        trk, rows = _obs(a.obs, a.trk)
        obs = {trk: rows}
    col = cf.RULE["colour"]
    return {t: [[r["ra"], r["dec"], r["mjd"], (float(r["mag"]) - col.get(r.get("band") or "", 0.0)) if r.get("mag") not in (None, "") else None]
                for r in rows] for t, rows in obs.items()}


def cmd_confirm(a, cfg, dry=False):
    from . import confirm as cf, expindex, images, known
    c = cfg["confirm"]
    if not net.contact():
        raise BadInput("confirm sends exposure ids to the archives: set [net] contact (or ORBITSIFT_CONTACT) first")
    paths = a.exposures or c["exposures"] or sorted(str(p) for p in (config.cache_dir() / "exposures").glob("*.csv.gz"))
    if not paths:
        raise BadInput("no exposure table: pass --exposures PATH or build one with 'orbitsift exposures build'")
    T = expindex.load(paths)
    keep = {"decam": "DECam", "cfht": "MegaCam", "hsc": "HSC"}
    want = [keep[x] for x in (a.archives or "decam,cfht,hsc").split(",")]
    T = {k: v[np.isin(T["inst"], want)] for k, v in T.items()}
    images.CCD_CACHE = c["ccd_cache"] or os.environ.get("ORBITSIFT_CCDCACHE") or str(config.cache_dir() / "ccdcache")
    net.settings["max_concurrent"] = max(1, min(int(a.streams or c["streams"]), int(cfg["net"]["max_concurrent"])))
    rule_over = dict(c["rule"])
    if a.max_exposures:
        rule_over["max_exposures"] = a.max_exposures
    mpc = None if dry else [known.mpc_file("Distant.txt", a.refresh)] + ([known.mpc_file("MPCORB.DAT.gz", a.refresh)] if a.mpcorb else [])
    out, rep = {}, None
    for trk, det in _confirm_tracks(a).items():
        try:
            rep = cf.run(det, T, trk, rule_over, a.twins if a.twins is not None else c["twins"], a.backend or c["backend"],
                         a.registry or c["registry"] or None, mpc, dry_run=dry, bulk_ok=a.bulk_ok, bulk_ccds=c["bulk_ccds"])
        except ValueError as e:
            raise BadInput(str(e)) from None
        out[trk] = rep
        if dry:
            n = rep.get("plan", {})
            per = {}
            for x in n.get("exposures", []):
                per[x["inst"]] = per.get(x["inst"], 0) + 1
            print(f"{trk}: {len(n.get('exposures', []))} exposures planned ({', '.join(f'{k} {v}' for k, v in sorted(per.items())) or 'none'}; "
                  f"{n.get('n_eligible_exp', 0)} eligible on {n.get('n_eligible_nights', 0)} nights), {n.get('search', 0)} for "
                  f"search mode, {n.get('listed', 0)} listed for extend; at most {rep.get('ccds_at_most', 0)} CCDs to fetch "
                  f"(HSC: SMOKA request files only); testable {n.get('testable')}")
            continue
        stem = a.output if a.output and not a.all else f"{trk}_confirm.json"
        new = [r for r in rep.get("rows_new", []) if r.get("ok")]
        if new:
            rows = [ades.row(trk[:8], r["mid"], r["ra"], r["dec"], r["sig"], r["sig"], None, None, r.get("band"), stn=r["site"],
                             ast_cat="Gaia3") for r in new]
            psv = str(Path(stem).with_suffix(".psv"))
            ades.write(psv, [(["# version=2017"], rows)])
            rep["psv_warnings"] = ades.lint(psv, "Gaia3")
            for w in rep["psv_warnings"]:
                print(f"warning: {psv}: {w['message']}")
        _dump(rep, stem)
        hsc = [x for x in rep.get("plan", {}).get("exposures", []) if x["inst"] == "HSC"]
        if hsc:                                          # HSC: request files for the user to send (nothing is sent here)
            from .archives import smoka
            st = cf.start(det, cf.RULE, T=T)
            pos = lambda mjd, site: cf.orbit.predict(st["S"][:50], st["t0"], [mjd], smoka.SITE)
            ex = [dict(id=x["exposure"], mjd=x["mid"] - x["exptime"] / 172800, exptime=x["exptime"], inst="HSC", date=x["date"],
                       filt=x["band"]) for x in hsc]
            try:
                req = smoka.request(ex, lambda m, s_: tuple(v[:, 0] for v in pos(m, s_)))
                for k, txt in req.items():
                    if txt:
                        Path(f"{trk}_smoka_{k}.txt").write_text(txt)
                print(f"{trk}: {len(hsc)} HSC exposures -> {trk}_smoka_science.txt (send it to SMOKA yourself; nothing was sent)")
            except (ValueError, net.ServiceError) as e:
                print(f"{trk}: {len(hsc)} HSC exposures planned; no SMOKA request file ({e})")
        R = rep.get("rates", {})
        tw, kn = R.get("twins", {}), R.get("knowns", {})
        print(f"{trk}: {rep['verdict']} (tier {rep['tier']}" + (f"; failing: {', '.join(rep['failed'])}" if rep.get("failed") else "")
              + f"). {tw.get('this_run', [0, 0])[0]} of {tw.get('this_run', [0, 0])[1]} testable twins pass"
              + (f"; in validation {tw['preset'][0]} of {tw['preset'][1]} testable twins pass (95 % limit {100 * tw['upper95']:.1f} %) "
                 f"and {kn['preset'][0]} of {kn['preset'][1]} testable known objects pass ({100 * kn['preset'][0] / kn['preset'][1]:.0f} %)"
                 if "preset" in tw and isinstance(kn.get("preset"), list) else ""))
    if dry:
        n = sum(r.get("ccds_at_most", 0) for r in out.values())
        return dict(verdict="dry_run", tracks=out, fetch=[], queries=n, download_mb=32 * n, est_seconds=(2 * n, 30 * n),
                    compute=f"{len(out)} track(s), at most {n} CCDs (about 32 MB and 2-30 s each)")
    if a.all:
        _dump(dict(tracks={k: dict(verdict=v["verdict"], tier=v["tier"]) for k, v in out.items()}), a.output or "confirm_batch.json")
        return dict(verdict="done", tracks={k: v["verdict"] for k, v in out.items()})
    return rep


def cmd_exposures(a, cfg):
    from . import expindex
    if a.action == "status":
        paths = a.paths or sorted(str(p) for p in (config.cache_dir() / "exposures").glob("*.csv.gz"))
        for p in paths:
            T = expindex.read(p)
            m = T["mjd_mid"][np.isfinite(T["mjd_mid"])]
            print(f"{p}: {len(T['exposure'])} exposures, {', '.join(sorted(set(T['inst'].tolist())))}, MJD "
                  f"{m.min():.0f}-{m.max():.0f}, measured depth {np.mean(T['depth_src'] == 'table'):.0%}" if len(m) else f"{p}: empty")
        return dict(verdict="done", tables=len(paths))
    if not a.archive:
        raise BadInput("exposures build needs --archive")
    return dict(verdict="done", table=str(expindex.build(a.archive, a.start, a.end, a.output)))


def _confirm_parser(add, fitter):
    p = add("confirm", help="an independent image test of a candidate on exposures it was never found on, with controls",
            description="Orbit and 400 clones from the rows alone; the exposures of the local tables that hold it (decided "
            "here); forced photometry and a shift-and-stack on the unused ones with 8 local and 24 null tracks and shifted "
            "twins; the rows checked on their own images; joint refit, leave-one-opposition-out, the known-object check; a "
            "tiered verdict with the frozen thresholds of presets/confirm_v2.json. Only exposure and file ids leave the "
            "machine (strict outbound mode).")
    p.add_argument("obs", help="ADES PSV (rows at mid-exposure; NSC DR2 start times are moved to mid) or a link file with --links")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--all", action="store_true", help="every track of the PSV -> confirm_batch.json")
    p.add_argument("--links", help="link names of a link file (comma separated)")
    p.add_argument("--exposures", action="append", help="exposure table (repeatable; default [confirm] exposures, else "
                   "<cache>/exposures/*.csv.gz)")
    p.add_argument("--archives", help="decam,cfht,hsc (default all three; HSC: SMOKA request files only)")
    p.add_argument("--registry", action="append", help="ADES PSV file or folder of your registered objects and candidates "
                   "(repeatable; the duplicate check; without it full_bar cannot be reached)")
    p.add_argument("--twins", type=int, help="shifted twins per target (default 4)")
    p.add_argument("--max-exposures", type=int, help="unused exposures measured at most (default 12: the frozen rule)")
    p.add_argument("--streams", type=int, help="concurrent requests per host (default 1, at most [net] max_concurrent)")
    p.add_argument("--mpcorb", action="store_true", help="the known-object check also with MPCORB.DAT.gz (~80 MB)")
    p.add_argument("--refresh", action="store_true", help="download the MPC files again")
    p.add_argument("--bulk-ok", action="store_true", help="allow a plan above [confirm] bulk_ccds downloads (write to the archive first)")
    fitter(p)
    p.add_argument("-o", "--output", help="output JSON (default <trk>_confirm.json)")
    p.set_defaults(fn=cmd_confirm)
    p = add("exposures", help="build or inspect the local exposure tables of confirm (date-range queries only)")
    p.add_argument("action", choices=("build", "status"))
    p.add_argument("paths", nargs="*", help="tables (status)")
    p.add_argument("--archive", choices=("decam-nsc", "decam", "cfht", "hsc"), help="the archive whose table to build")
    p.add_argument("--start", help="first date (YYYY-MM-DD)")
    p.add_argument("--end", help="last date (YYYY-MM-DD)")
    p.add_argument("-o", "--output", help="table path (default <cache>/exposures/<archive>.csv.gz)")
    p.set_defaults(fn=cmd_exposures)


DRY["confirm"] = lambda a, cfg: cmd_confirm(a, cfg, dry=True)


# ---- inputs key: an output whose stored key matches is up to date and is not recomputed ----

_NOKEY = {"json", "force", "dry_run", "config", "cache_dir", "output", "outdir", "download_dir", "obs", "links", "out", "key", "fn"}


def _key(a, cfg):
    args = {k: v for k, v in vars(a).items() if k not in _NOKEY and not (k.endswith("backend") and v == "internal")}
    files = {k: hashlib.sha256(Path(getattr(a, k)).read_bytes()).hexdigest() for k in ("obs", "links", "diasource", "detectors")
             if getattr(a, k, None)}
    if a.cmd == "link" and getattr(a, "rows", None):
        files.update({k: hashlib.sha256(Path(f).read_bytes()).hexdigest() for k, f in (("rows", _rows_file(a)), ("exposures", a.exposures)) if f})
    if a.cmd == "forced":
        args["end"] = _forced_end(a, cfg)
    if a.cmd == "known-check":                  # the MPC files change every day: a result is up to date for that day
        args["day"] = str(np.datetime64("today"))
    cf = {k: v for k, v in cfg.items() if k not in ("cache_dir", "net")}
    plug = (plugins.fingerprint("vetters") if a.cmd in ("vet", "run") else [],
            plugins.fingerprint("sources") if getattr(a, "source", None) else [])
    blob = json.dumps([__version__, args, files, cf, plug], sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def _out(a):
    c = a.cmd
    if c == "link":
        return a.output or f"{_region(a)[2]}_links.json"
    if c == "vet":
        return a.output or str(Path(a.links).with_name(Path(a.links).stem.replace("_links", "") + "_vet.json"))
    if c == "run":
        return str(Path(a.outdir) / f"{tiles.tile(*a.tile)['id']}_vet.json")
    if c in ("fit", "precover", "forced", "extend"):
        return a.output or f"{_obs(a.obs, a.trk)[0]}_{dict(fit='orbit', precover='precovery', forced='forced', extend='extend')[c]}.json"
    if c == "itf":
        return a.output or f"{_obs(a.obs, a.trk)[0]}_itf.json"
    if c == "unused":
        return a.output or f"{_obs(a.obs, a.trk)[0]}_unused.json"
    if c == "identify":
        return a.output or f"{_obs(a.obs, a.trk)[0]}_identify.json"
    if c == "known-check":
        return a.output or f"{_obs(a.obs, a.trk)[0]}_knowncheck.json"
    if c == "lov":
        return a.output or f"{_obs(a.obs, a.trk)[0]}_lov.json"
    if c == "extract":
        return a.output or Path(a.image).name.split(".")[0] + "_cat.json"
    if c == "seeds":
        return str(Path(a.outdir) / "seeds.json")
    if c == "rubin":
        return None if a.adql else str(Path(a.outdir) / f"{tiles.tile(*a.tile)['id']}_rubin.json")
    if c == "classify":
        return a.output or f"{_obs(a.obs, a.trk)[0]}_classes.json"
    if c == "libration":
        return a.output or f"{'elements' if a.elements else _obs(a.obs, a.trk)[0]}_libration.json"
    return None


def _up_to_date(path, key):
    """The stored result of an output made from the same inputs, or None."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    s = (doc.get("result") or doc.get("summary")) if doc.get("inputs", {}).get("key") == key else None
    return s if isinstance(s, dict) and s.get("complete", True) and "verdict" in s else None


def _print_plan(p):
    for i in p["fetch"]:
        print(f"  {'cached ' if i['cached'] else 'fetch  '} {i['service']:16s} {i['what']}" + (" (count known after linking)" if "n" in i and i["n"] is None else f" (x{i['n']})" if i.get("n", 1) != 1 else ""))
    print(f"would make {p['queries']} queries, download ~{p['download_mb']} MB, take ~{p['est_seconds'][0]}-{p['est_seconds'][1]} s"
          f"; compute: {p['compute']}" + ("; output up to date, would skip" if p.get("would_skip") else ""))


class _Parser(argparse.ArgumentParser):
    """Usage errors as a JSON document too when --json is on the command line (exit 2 either way)."""
    json_errors = False

    def error(self, message):
        if self.json_errors:
            err = dict(kind="bad_input", message=f"{self.prog}: {message}")
            print(json.dumps(dict(schema=SCHEMA, command=None, orbitsift=__version__, ok=False, exit_code=EXIT["bad_input"],
                                  output=None, skipped=False, result=None, error=err)))
        super().error(message)


def build_parser():
    ap = _Parser(prog="orbitsift", description="Find slow moving Solar System objects (TNOs, Neptune Trojans, "
                                 "distant planets) in NSC DR2 and archival DECam images.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", help="TOML settings file (default: ./orbitsift.toml if present)")
    ap.add_argument("--cache-dir", help="where downloaded catalogue tiles, archive queries and CCDs are kept")
    ap.add_argument("--site", help="MPC observatory code of the images (default W84 = DECam)")
    ap.add_argument("--json", action="store_true", help="print one JSON result on stdout (human text goes to stderr)")
    common = _Parser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="print one JSON result on stdout (human text goes to stderr)")
    common.add_argument("--dry-run", action="store_true", help="report what would be fetched and computed; do nothing")
    common.add_argument("--force", action="store_true", help="recompute even if the output is up to date")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")
    add = lambda name, **kw: sub.add_parser(name, parents=[common], **kw)

    def region(p):
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--tile", nargs=2, type=float, metavar=("RA", "DEC"), help="the 1x1 deg tile containing RA, DEC")
        g.add_argument("--box", nargs=4, type=float, metavar=("RA0", "RA1", "DEC0", "DEC1"), help="any RA/Dec box [deg]")
        p.add_argument("--near", action="store_true", help="near mode: 8-35 AU, any direction of motion (Centaurs, Uranus "
                       "Trojans, retrograde), seeds from the tile or box, data 2.5 deg around it; vet applies the near rules")
        p.add_argument("--blocks", type=int, default=1, metavar="N", help="cross-tile linking: link on the N x N tiles around "
                       "--tile (N odd, e.g. 3) and keep the links centred in it; an object near 30 AU crosses a tile in a season")

    def link_opts(p):
        p.add_argument("--mode", choices=sorted(MODES), default="tno", help="preset: tno 30-150 AU (default), mid 15-30 AU "
                       "(seeds within 20 d), far 80-1500 AU (seeds within 120 d; vet keeps >= 5 nights, bound fit <= 0.3\"), "
                       "multiyear 80-3000 AU in three passes with seeds within 120/250/600 d, extended over all years, "
                       "dense 25-80 AU with the anchor linker for crowded tiles (exposure cap, clump mask; one tile)")
        p.add_argument("--dist", nargs=2, type=float, metavar=("MIN", "MAX"), help="distance range [AU] (default 30 150)")
        p.add_argument("--dtmax", type=float, help="max days between seed nights (default 40)")
        p.add_argument("--min-nights", type=int, help="min distinct nights in a link (default 4)")

    def vet_opts(p):
        p.add_argument("--no-static", action="store_true", help="skip the per-detection static-source TAP queries")
        p.add_argument("--no-kepler", action="store_true", help="skip the two-body orbit test")
        p.add_argument("--ident", action="store_true", help="look up known objects (JPL sb_ident) for survivors")

    def obs_opts(p, samples=1000):
        p.add_argument("obs", help="ADES PSV file with the observations")
        p.add_argument("--trk", help="track id (trkSub/provID/permID) if the file holds several")
        p.add_argument("--samples", type=int, default=samples, help=f"orbit uncertainty samples (default {samples})")

    p = add("fetch", help="download and cache NSC DR2 single-night objects and exposures of a region")
    region(p)
    p.set_defaults(fn=cmd_fetch)
    p = add("link", help="link single-night objects across nights into candidate movers")
    region(p)
    link_opts(p)
    p.add_argument("--source", help="detections from a source plugin instead of NSC DR2 (see 'plugins')")
    p.add_argument("--rows", help="detections from a local table of standard rows instead of NSC DR2: a file, or a folder of "
                   "<tile>.csv.gz (as 'rubin' writes; give the images' site with --site)")
    p.add_argument("--exposures", help="the exposure table of --rows (CSV), for --mode dense")
    p.add_argument("-o", "--output", help="output JSON (default <tile>_links.json)")
    p.set_defaults(fn=lambda a, cfg: cmd_link(a, cfg)["summary"])
    p = add("vet", help="apply the vetoes (missing nights, cosmic rays, trails, static, Kepler) to links")
    p.add_argument("links", help="output of 'link'")
    vet_opts(p)
    p.add_argument("-o", "--output", help="output JSON (default <tile>_vet.json)")
    p.set_defaults(fn=cmd_vet)
    fitter = lambda p, flag="--backend": p.add_argument(flag, choices=("internal", "findorb"), default="internal", help=(
        "orbit fitter: internal (default) or Find_Orb (external 'fo', see README)"))
    p = add("fit", help="fit a barycentric orbit to ADES observations")
    obs_opts(p, 0)
    p.add_argument("--backend", choices=("auto", "internal", "findorb"), default="auto", help=(
        "orbit fitter: auto (default: Find_Orb for arcs of >= [orbit] findorb_min_seasons seasons when installed, else internal with "
        "a warning), internal or "
        "Find_Orb (external 'fo', see README)"))
    p.add_argument("--unbound", action="store_true", help="parabolic and hyperbolic orbits too (comets); internal fitter")
    p.add_argument("--r-min", type=float, help="smallest barycentric distance of the grid [AU] (default [orbit] r_min, 15; ~1 is the floor)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_orbit.json)")
    p.set_defaults(fn=cmd_fit)
    p = add("precover", help="search NSC DR2 for earlier/later detections of an object")
    obs_opts(p)
    p.add_argument("--max-tiles", type=int, default=40, help="max catalogue tiles to download (default 40)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_precovery.json)")
    p.set_defaults(fn=cmd_precover)
    p = add("forced", help="forced PSF measurements on archival DECam CCDs at the predicted positions")
    obs_opts(p)
    p.add_argument("--max-ext", type=float, help="use dates when the 95%% position cloud is < 2 x this [arcsec] (default 13)")
    p.add_argument("--start", help="first date (default 2012-09-01)")
    p.add_argument("--end", help="last date (default today)")
    p.add_argument("--min-snr", type=float, help="S/N cut for 'accepted' (default 5)")
    fitter(p)                                           # the refit with the accepted measurements (confirmation)
    p.add_argument("--measure", dest="measure_backend", choices=("internal", "photutils"), default="internal",
                   help="forced PSF measurement: internal (default) or photutils (extra 'photutils', see README)")
    p.add_argument("--download-dir", help="where CCDs are stored (default <cache>/ccd)")
    p.add_argument("--plot", action="store_true", help="save a stamp montage (needs matplotlib)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_forced.json)")
    p.set_defaults(fn=cmd_forced)
    p = add("extend", help="extend a short-arc orbit with images from several archives (SSOIS + shift-and-stack)",
            description="Extend a short arc with archival images: orbit clones -> CADC SSOIS 'orbel' search (only the clones' "
            "elements are sent) -> CCD cutouts from the archives -> shift-and-stack along the clones against 96 control tracks -> "
            "PSF fit per exposure and static test -> refit; repeated while the smaller cloud reaches new nights. Archives: cadc "
            "(CFHT MegaCam), noirlab (DECam; older Mosaic and 90Prime raw), eso (VST raw; VIMOS, WFI, EMMI raw), ps1 (Pan-STARRS1 "
            "warps, V <= 23.5), sdss (SDSS frames), ing (INT WFC), smoka (Subaru HSC: request mail bodies written for you, frames "
            "used once downloaded; an account is needed), listing (Gemini: listed with instructions, never downloaded). Confirmed = >= 2 new nights, refit rms <= 0.12\", consistent "
            "magnitudes, every point found again by a second forced pass at the final orbit; do the known-object check yourself.")
    obs_opts(p, 20000)
    from .archives import NAMES as archive_names
    p.add_argument("--archives", default=",".join(archive_names),
                   help=f"comma-separated archives (default: all: {','.join(archive_names)})")
    p.add_argument("--start", default="2003-01-01", help="first date searched (default 2003-01-01)")
    p.add_argument("--end", help="last date searched (default today)")
    p.add_argument("--ssois-clones", type=int, default=24, help="orbit clones sent to SSOIS per iteration (default 24)")
    p.add_argument("--exposures", action="append", help="local exposure table (CSV; repeatable): exposures are selected here "
                   "from predicted clone positions, nothing is sent (required unless --allow-ssois)")
    p.add_argument("--allow-ssois", action="store_true", help="send the clones' elements to SSOIS: DESIGNATED objects only")
    p.add_argument("--allow-cutouts", action="store_true", help="ask CADC/PS1 for cutouts around the clones (the box gives the "
                   "position to ~2'): DESIGNATED objects only; without it leave cadc and ps1 out of --archives")
    p.add_argument("--max-ext", type=float, default=600.0, help="use exposures where the 95%% clone cloud is shorter than this [arcsec] (default 600)")
    p.add_argument("--max-exposures", type=int, default=40, help="exposures measured per iteration (default 40)")
    p.add_argument("--per-night", type=int, default=4, help="exposures per night and site per iteration (default 4)")
    p.add_argument("--max-iter", type=int, default=6, help="max iterations (default 6)")
    p.add_argument("--min-snr", type=float, default=5.0, help="S/N of an accepted point (default 5)")
    p.add_argument("--cloud", choices=("auto", "both"), default="auto", help="clones: 'auto' (ranging under 300 days, else the "
                   "covariance) or 'both' (their union: either alone can miss an arc of a few nights extrapolated by years)")
    p.add_argument("--no-loo", dest="loo", action="store_false", help="skip leave-one-night-out (by default every new night "
                   "is re-measured at an orbit fitted without it, against the 96 controls; output key leave_one_out). "
                   "Without it the verdict cannot be 'consistent'")
    fitter(p)                                           # the reported refit; the search loop uses the internal fitter
    p.add_argument("-o", "--output", help="output JSON (default <trk>_extend.json)")
    p.set_defaults(fn=cmd_extend)
    p = add("libration", help="N-body test for Neptune-Trojan libration (orbit clones)")
    p.add_argument("obs", nargs="?", help="ADES PSV file (orbit is fitted, clones drawn from its uncertainty)")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--elements", nargs=6, type=float, metavar=("A", "E", "I", "NODE", "PERI", "M"),
                   help="heliocentric ecliptic J2000 elements instead of observations [AU, deg]")
    p.add_argument("--epoch", type=float, help="epoch of --elements (JD TDB)")
    p.add_argument("--kyr", type=float, default=100.0, help="integration length [kyr] (default 100)")
    p.add_argument("--clones", type=int, default=20, help="clones besides the nominal orbit (default 20)")
    p.add_argument("--plot", action="store_true", help="save lambda_rel vs time (needs matplotlib)")
    p.add_argument("--backend", choices=("internal", "rebound"), default="internal",
                   help="integrator: internal (DOP853, default) or REBOUND WHFast (extra 'rebound')")
    fitter(p, "--fit-backend")
    p.add_argument("-o", "--output", help="output JSON")
    p.set_defaults(fn=cmd_libration)

    p = add("itf", help="the object's own unlinked tracklets in the MPC Isolated Tracklet File (a file you download)")
    p.add_argument("obs", help="ADES PSV file")
    p.add_argument("--itf", required=True, help="path of itf.txt.gz (MPC; about 1 GB; parsed once into an .npz next to it)")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--exclude", help="comma-separated ITF trkSubs to ignore (your own submissions are not independent)")
    p.add_argument("--samples", type=int, default=2000, help="orbit clones (default 2000)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_itf.json)")
    p.set_defaults(fn=cmd_itf)

    p = add("unused", help="the unused-exposure test: forced S/N at the predicted position on DECam exposures no fit used")
    p.add_argument("obs", help="ADES PSV file (every position you have: exposures they come from are excluded)")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--V", type=float, help="expected V (default: median magnitude of the observations + 0.3)")
    p.add_argument("--clones", type=int, default=400, help="orbit clones for the uncertainty (default 400)")
    p.add_argument("--start", default="2012-09-01", help="first date (default 2012-09-01)")
    p.add_argument("--end", default="2019-12-31", help="last date (default 2019-12-31: the NSC DR2 exposure table)")
    p.add_argument("--max-exposures", type=int, default=40, help="exposures measured at most (default 40; ~1 CCD download each)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_unused.json)")
    p.set_defaults(fn=cmd_unused)

    p = add("identify", help="known objects near the whole orbit cloud: inverse SBDB screen + forward check to a recent date")
    p.add_argument("obs", help="ADES PSV file")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--clones", type=int, default=50, help="orbit clones besides the nominal (default 50)")
    p.add_argument("--cloud", choices=("auto", "both"), default="both", help="clones: auto or both (ranging + covariance; default)")
    p.add_argument("--date", help="forward-check date (default today)")
    p.add_argument("--fwd-site", default="500", help="MPC site of the forward check (default 500, geocentre)")
    p.add_argument("--refresh", action="store_true", help="download the SBDB list again (recent discoveries)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_identify.json)")
    p.set_defaults(fn=cmd_identify)

    p = add("survey-sim", help="OrbitSift Archival Survey Simulator: which objects of a model population the survey would have found",
            description="Forward model of the selection of the OrbitSift Archival Survey (four characterised pipelines: NSC dense, NSC "
            "multi-year, d25 dense, d25 multi-year): positions at every archival exposure (two-body), chip geometry, the calibrated "
            "detection model, each pipeline's frozen geometric rule per unit, and the measured link probability. Reads a data directory "
            "(oass_v1/: exposures, models; no position of any undesignated object). Writes per object p_found and a draw per pipeline.")
    p.add_argument("model", help="CSV with a, e, inc, node, peri, M (deg), epoch (MJD TDB), H; optional frame (helio|bary), colour_slope, amp")
    p.add_argument("--data", required=True, help="the simulator data directory (oass_v1)")
    p.add_argument("--output", default="survey_sim.csv", help="per-object result CSV (default survey_sim.csv)")
    p.add_argument("--seed", type=int, default=1, help="random seed of the detection and link draws")
    p.set_defaults(fn=cmd_survey_sim)

    p = add("known-check", help="designated objects that are this object: compared at THEIR observed dates, decided with their rows",
            description="Known-object check the right way round: our orbit (and clones) at each MPC object's own first/middle/last "
            "arc date against its MPC orbit there (Distant.txt; --mpcorb adds MPCORB objects with a > 5.5 AU), a local two-body "
            "linkage with 5 positions of its orbit, then its published astrometry (MPC get-obs, by designation only) in a joint "
            "fit: match = >= 90% of rows used, rms < 0.4\", every row < 1.5\". Catches designated objects with arcs of days to "
            "weeks that a cone at our epochs misses. Nothing about the object is sent anywhere. It cannot see orbits not yet "
            "published: run it again after the MPC's daily updates and before any submission.")
    p.add_argument("obs", help="ADES PSV file with the observations (best the whole arc)")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--clones", type=int, default=40, help="orbit clones for our uncertainty at their dates (default 40)")
    p.add_argument("--mpcorb", action="store_true", help="also MPCORB.DAT.gz (~80 MB) for objects with a > 5.5 AU not in Distant.txt")
    p.add_argument("--refresh", action="store_true", help="download the MPC files and published rows again")
    fitter(p)                                            # the joint fit of the decisive test; the screen is internal
    p.add_argument("-o", "--output", help="output JSON (default <trk>_knowncheck.json)")
    p.set_defaults(fn=cmd_known_check)

    _confirm_parser(add, fitter)

    p = add("lov", help="NSC DR2 detections of a short-arc object in other seasons, along its line of variations, with controls",
            description="Archive search along the line of variations: the LOV of the fit (dchi2 <= 16), its width from draws of "
            "the other five parameters, NSC DR2 single-night objects within that width and 0.8 mag of the predicted magnitude, "
            "groups refitted and grown (rms <= 0.2\", every point <= 0.6\"). Hit: >= 2 nights in one new season or >= 3 in "
            "all; strong: >= 3 over >= 2 new seasons or >= 4, magnitudes within 1.2 mag. The same for the arc rotated by "
            "+-3 and +-6 deg about the ecliptic pole (controls); leave-one-season-out on the best strong hit. A hit is a "
            "locator: measure its points on the images (lov.verify, forced) before using them.")
    p.add_argument("obs", help="ADES PSV file with the observations")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--start", default="2012-09-01", help="first date searched (default 2012-09-01)")
    p.add_argument("--end", default="2019-12-31", help="last date searched (default 2019-12-31: the end of NSC DR2)")
    p.add_argument("--controls", default="1,2,3,4", help="controls to run: 1,2,3,4 = rotations by +3,-3,+6,-6 deg "
                   "(default all; '' none)")
    p.add_argument("--verify", action="store_true", help="measure the best hit's points on their DECam images (lov.verify; "
                   "one NOIRLab CCD download, ~32 MB, per point)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_lov.json)")
    p.set_defaults(fn=cmd_lov)

    p = add("seeds", help="multi-year seeds: the dense anchor linker with DES-style windows on 1-deg tiles and 2-deg boxes "
            "of a region, from local NSC DR2 orphan tile files (docs/guide-multiyear.md)")
    p.add_argument("--rows", required=True, help="folder of orphan tile files <tile>.csv.gz (catalog.orphans columns; tile "
                   "026+00 = RA 26-27, Dec 0-1, cut with a 0.15 deg margin, RA margin 0.15 / cos(dec + 0.5))")
    p.add_argument("--exposures", required=True, help="NSC DR2 exposure table, CSV(.gz): exposure, mjd, filter, exptime, ra, dec, depth95")
    p.add_argument("--region", nargs=4, type=float, required=True, metavar=("RA0", "RA1", "DEC0", "DEC1"), help="whole degrees")
    p.add_argument("--boxes", type=int, default=2, metavar="N", help="also seed N x N degree boxes, both lattice offsets (default 2; 0 = tiles only)")
    p.add_argument("--origin", nargs=2, type=int, metavar=("RA", "DEC"), help="a corner of the box lattice (default: the region's; "
                   "the 2026 pilot used 0 -7)")
    p.add_argument("--observer", choices=("ctio", "site"), default="ctio", help="ctio: the survey's observer (default; reproduces its "
                   "seeds); site: orbit.observer with --site (MPC parallax constants)")
    p.add_argument("--par", nargs="*", metavar="K=V", help="override seed windows (multiyear.WINDOWS / dense.PAR), e.g. dtmax=120 k=64")
    p.add_argument("--catalogue", action="store_true", help="also write the growth catalogue (loader rows + other orphan rows) as catalogue.npz")
    p.add_argument("--control", metavar="shiftN", help="seeds of a shift control: every night moved rigidly by 20-60\" per axis "
                   "(random per night, seeded by N; growth.shift); use its own --outdir")
    p.add_argument("-o", "--outdir", default="seeds", help="output folder (default ./seeds)")
    p.set_defaults(fn=cmd_seeds)

    p = add("grow", help="multi-year growth: grow the seeds of 'seeds' over all years of the catalogue, final rule, duplicate "
            "rule (docs/guide-multiyear.md); needs the native kernels")
    p.add_argument("--seeds", nargs="+", required=True, metavar="DIR", help="output folder(s) of 'seeds' (tiles/, b20/, b21/)")
    p.add_argument("--catalogue", nargs="+", required=True, metavar="NPZ", help="catalogue.npz of 'seeds --catalogue' (one per region)")
    p.add_argument("--kernel", required=True, help="JPL DE440s kernel (de440s.bsp): the Earth's position")
    p.add_argument("--preset", choices=("a2",), help="a frozen rule (a2: the 2026 survey's, presets/a2.json); without it the "
                   "pilot's start values (growth.PAR)")
    p.add_argument("--control", metavar="shiftN", help="a shift control: the catalogue is shifted as the seeds were "
                   "(seeds --control shiftN)")
    p.add_argument("--par", nargs="*", metavar="K=V", help="override growth parameters (growth.PAR, FINAL), e.g. maxc=3000 fchi=2")
    p.add_argument("--threads", type=int, default=4, help="threads of the kernel (default 4; results do not depend on it)")
    p.add_argument("-o", "--output", help="output JSON (default cand_<real|shiftN>.json)")
    p.set_defaults(fn=cmd_grow)

    p = add("recover", help="seeded recovery: the published astrometry of one designated object grown over the multi-year "
            "catalogue with the frozen rule of the survey (docs/guide-recover.md); needs the native kernels")
    p.add_argument("designation", nargs="?", help="designation (its published rows come from MPC get-obs: only the designation is sent)")
    p.add_argument("--astrometry", metavar="JSON", help="published rows as a local file (get-obs ADES_DF JSON) instead of get-obs")
    p.add_argument("--catalogue", nargs="+", metavar="NPZ", help="catalogue.npz of 'seeds --catalogue' covering the corridor")
    p.add_argument("--kernel", help="JPL DE440s kernel (de440s.bsp): the Earth's position")
    p.add_argument("--control", metavar="shiftN", help="a shift control: the catalogue rows are moved (20-60\" per night), the seed is not")
    p.add_argument("--H", type=float, help="absolute magnitude, used only if no published row has a magnitude")
    p.add_argument("--par", nargs="*", metavar="K=V", help="override growth parameters of the frozen rule (results are then not the rule's)")
    p.add_argument("--plan", nargs=2, type=float, metavar=("MJD0", "MJD1"), help="only list the tiles within --margin of the nominal "
                   "track between two dates (what the catalogue must cover)")
    p.add_argument("--margin", type=float, default=0.5, help="deg around the nominal track for --plan (default 0.5)")
    p.add_argument("--self-test", action="store_true", help="the survey's self-check (synthetic object, real + shift control); needs --kernel")
    p.add_argument("--threads", type=int, default=4, help="threads of the kernel (default 4; results do not depend on it)")
    p.add_argument("-o", "--output", help="output JSON (default recover_<designation>_<real|shiftN>.json)")
    p.set_defaults(fn=cmd_recover)

    p = add("rubin", help="Rubin Observatory detections as standard tables: public alerts from a broker, or saved RSP tables")
    p.add_argument("--tile", nargs=2, type=float, required=True, metavar=("RA", "DEC"), help="the 1x1 deg tile containing RA, DEC")
    p.add_argument("--start", help="first UTC date (YYYY-MM-DD) of the diaObjects' first detection")
    p.add_argument("--end", help="last UTC date")
    p.add_argument("--broker", default="fink", help="alert broker (default fink: public REST service, no account)")
    p.add_argument("--adql", action="store_true", help="only print the two ADQL queries for the Rubin Science Platform (you run "
                   "them with your own data rights; nothing is sent)")
    p.add_argument("--release", default="dp2", choices=("dp1", "dp2"), help="RSP release of --adql (default dp2)")
    p.add_argument("--diasource", metavar="CSV", help="convert a saved RSP DiaSource table instead of asking a broker (schema "
                   "level: not tested on real RSP data)")
    p.add_argument("--detectors", metavar="CSV", help="with --diasource: the saved CcdVisit (DP1) / VisitDetector (DP2) table; "
                   "without it the exposure table is rebuilt from the detections")
    p.add_argument("--known", action="store_true", help="keep detections Rubin tied to a known object (ssObjectId)")
    p.add_argument("--min-reliability", type=float, default=0.0, help="drop detections below this real/bogus score (default 0: no cut)")
    p.add_argument("-o", "--outdir", default="rubin", help="output folder (default ./rubin): <tile>.csv.gz, exposures.csv")
    p.set_defaults(fn=cmd_rubin)
    p = add("extract", help="single-epoch source catalogue of a DECam Community Pipeline exposure (image + data-quality mask)")
    p.add_argument("image", help="CP image (*_ooi_*.fits.fz), all CCDs or some")
    p.add_argument("mask", help="its data-quality file (*_ood_*.fits.fz, same CCDs)")
    p.add_argument("--mask-dq7", action="store_true", help="also mask DQ code 7 (CP 'diff detect'); kept by default because it "
                   "sits on moving objects in repeat sequences (docs/guide-catalogue.md)")
    p.add_argument("-o", "--output", help="output JSON (default <image>_cat.json; the rows go to <same name>.csv.gz)")
    p.set_defaults(fn=cmd_extract)

    p = add("blindcheck", help="blind search for moving sources on registered FITS frames, notes sealed with their sha256 "
            "before a prediction is opened; then --compare with an ephemeris")
    p.add_argument("fields", nargs="*", metavar="FIELD", help="FITS cube with a time table, or a directory of registered frames")
    p.add_argument("--vmin", type=float, default=1.0, help="slowest rate searched [\"/h] (default 1)")
    p.add_argument("--vmax", type=float, default=50.0, help="fastest rate of the shift-and-stack [\"/h] (default 50; the "
                   "linking of single-frame detections goes to 150)")
    p.add_argument("--step-px", type=float, default=2.0, help="rate grid step: total displacement over the sequence [px] (default 2)")
    p.add_argument("--snr", type=float, default=5.0, help="stack detection threshold [sigma] (default 5)")
    p.add_argument("--inject", type=int, default=10, help="synthetic movers per level and field for the completeness (0: none)")
    p.add_argument("--compare", metavar="EPHEM", help="second pass: CSV with ra, dec and mjd or utc (e.g. satfit --ephem)")
    p.add_argument("--notes", help="with --compare: the sealed notes of the first pass")
    p.add_argument("--tol", type=float, default=2.0, help="with --compare: a track within this mean separation [\"] matches")
    p.add_argument("-o", "--output", help="notes JSON (default blindcheck_notes.json; <notes>.sha256 beside it) or, with "
                   "--compare, the comparison (default <notes>_compare.json)")
    p.set_defaults(fn=cmd_blindcheck)
    p = add("classify", help="dynamical class (resonant, Centaur, scattering, detached, classical) from a long REBOUND run")
    p.add_argument("obs", help="ADES PSV file (orbit and covariance are fitted; --fit-backend findorb as in the survey)")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--myr", type=float, default=10.0, help="integration length [Myr] (default 10)")
    p.add_argument("--clones", type=int, default=50, help="covariance clones besides the nominal orbit (default 50)")
    p.add_argument("--infl", type=float, default=1.0, help="covariance inflation in sigma (3: the check for arcs under 3 yr)")
    fitter(p, "--fit-backend")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_classes.json)")
    p.set_defaults(fn=cmd_classify)
    p = add("export-ades", help="write vetted links, accepted forced measurements or extend points as ADES PSV (never submits)")
    p.add_argument("input", help="output of 'vet', 'forced' or 'extend'")
    p.add_argument("-o", "--output", required=True, help="PSV file to write")
    p.add_argument("--links", help="comma-separated link numbers to export (default: all survivors)")
    p.add_argument("--first", type=int, default=1, help="number of the first trkSub (default 1)")
    p.add_argument("--submitter", help="submitter name, e.g. 'J. Smith' (default from config)")
    p.add_argument("--observers", help="comma-separated observer names (default: config, or the FITS OBSERVER keyword)")
    p.add_argument("--measurers", help="comma-separated measurer names (default: the submitter)")
    p.add_argument("--validate", action="store_true", help="check the file with the MPC validator (nothing is submitted)")
    p.add_argument("--email", help="e-mail address the MPC validator requires (default from config)")
    p.add_argument("--obj-type", default="TNO", help="object type for the validator (default TNO)")
    p.add_argument("--astcat", help="links of a local table (link --rows): the astCat of their positions (default Gaia3)")
    p.add_argument("--allow-ids", action="store_true", help="links: ask NSC DR2 for the measurements of the link's object ids "
                   "(the ids name the detections): DESIGNATED objects only")
    p.set_defaults(fn=cmd_export)
    p = add("run", help="fetch + link + vet one tile")
    p.add_argument("--tile", nargs=2, type=float, required=True, metavar=("RA", "DEC"), help="the 1x1 deg tile containing RA, DEC")
    p.add_argument("--box", default=None, help=argparse.SUPPRESS)
    p.add_argument("--blocks", type=int, default=1, metavar="N", help="cross-tile linking on the N x N tiles around --tile (see link)")
    p.add_argument("--near", action="store_true", help="near mode, 8-35 AU (see link)")
    link_opts(p)
    vet_opts(p)
    p.add_argument("--outdir", default=".", help="output directory (default .)")
    p.set_defaults(fn=cmd_run)
    p = add("plugins", help="list installed plugins and whether they load")
    core = set(sub.choices)
    p.set_defaults(fn=lambda a, cfg: cmd_plugins(a, cfg, core))
    if plugins.get("exporters"):
        p = add("export", help="write a vet or forced output with an exporter plugin")
        p.add_argument("input", help="output of 'vet' or 'forced'")
        p.add_argument("-o", "--output", required=True, help="file to write")
        p.add_argument("--format", required=True, choices=sorted(plugins.get("exporters")), help="exporter plugin")
        p.set_defaults(fn=cmd_export_plugin)
        core.add("export")
    for name, cmd in plugins.get("commands").items():
        if name in core:
            continue
        p = add(name, help=getattr(cmd, "help", None) or f"plugin command ({name})")
        cmd.add_arguments(p)
        p.set_defaults(fn=lambda a, cfg, cmd=cmd: dict(cmd.run(a, cfg) or {}))
    return ap


def _execute(a):
    """Run the parsed command -> (result dict, output path, skipped)."""
    if getattr(a, "plot", False):
        import importlib.util
        if importlib.util.find_spec("matplotlib") is None:
            raise BadInput("--plot needs matplotlib: pip install 'orbitsift[plots]'")
    try:
        cfg = config.load(a.config)
    except (ValueError, OSError) as e:
        raise BadInput(f"config: {e}") from None
    if a.cache_dir:
        cfg["cache_dir"] = a.cache_dir
    if a.site:
        cfg["site"] = a.site
    config.apply(cfg)
    a.out = _out(a)
    a.key = _key(a, cfg) if a.out else None
    old = _up_to_date(a.out, a.key) if a.out and not a.force else None
    if a.dry_run:
        if a.cmd not in DRY:
            return dict(verdict="dry_run", compute="unknown for this command", fetch=[]), a.out, False
        res = DRY[a.cmd](a, cfg)
        res["would_skip"] = old is not None
        _print_plan(res)
        return res, a.out, False
    if old is not None:
        print(f"{a.out} is up to date (same inputs and version); --force recomputes")
        return old, a.out, True
    res = a.fn(a, cfg)
    return (res if isinstance(res, dict) and "verdict" in res else dict(verdict="done", **(res or {}))), a.out, False


def main(argv=None):
    _Parser.json_errors = "--json" in (sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "libration" and not a.obs and not (a.elements and a.epoch):
        ap.error("libration needs an ADES file or --elements with --epoch")
    stdout = sys.stdout
    env = dict(schema=SCHEMA, command=a.cmd, orbitsift=__version__)
    res, out, skipped, err = None, None, False, None
    try:
        with contextlib.redirect_stdout(sys.stderr) if a.json else contextlib.nullcontext():
            res, out, skipped = _execute(a)
        v = str(res.get("verdict", ""))
        code = EXIT["no_result"] if v.startswith(("no_", "not_", "undecided")) else EXIT["ok"]
    except NoResult as e:
        res, code = dict(verdict=e.verdict, message=str(e)), EXIT["no_result"]
        print(e, file=sys.stderr)
    except KeyboardInterrupt:
        code, err = EXIT["interrupted"], dict(kind="interrupted", message="interrupted")
    except (BadInput, ValueError, FileNotFoundError, IsADirectoryError, PermissionError, net.OutboundBlocked) as e:
        code, err = EXIT["bad_input"], dict(kind="bad_input", message=str(e))
        print(err["message"], file=sys.stderr)
    except NET_ERRORS as e:
        code, err = EXIT["network"], dict(kind="network", message=f"{type(e).__name__}: {e}")
        print(f"network/service error: {err['message']} (cached results are kept; re-run to resume)", file=sys.stderr)
    except Exception as e:
        traceback.print_exc()
        code, err = EXIT["internal"], dict(kind="internal", message=f"{type(e).__name__}: {e}")
    if a.json:
        env.update(ok=code == 0, exit_code=code, output=out, skipped=skipped, result=res, error=err)
        print(json.dumps(_clean(env)), file=stdout)
    return code


if __name__ == "__main__":
    sys.exit(main())
