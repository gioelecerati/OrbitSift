"""Command-line interface: ``orbitsift <command> --help`` for each command."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import __version__, ades, catalog, config, tiles


def _dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print(f"wrote {path}")


def _region(a):
    """(box, tile or None, tag) from --tile / --box."""
    if a.tile:
        t = tiles.tile(*a.tile)
        return t["box"], t, t["id"]
    if a.box:
        ra0, ra1, dec0, dec1 = a.box
        return [ra0, ra1, dec0, dec1], None, f"box_{ra0:g}_{ra1:g}_{dec0:g}_{dec1:g}"
    raise SystemExit("give --tile RA DEC or --box RA0 RA1 DEC0 DEC1")


def _obs(path, trk):
    obs = ades.read(path)
    if trk is None:
        if len(obs) != 1:
            raise SystemExit(f"{path} holds {len(obs)} tracks ({', '.join(obs)}): choose one with --trk")
        trk = next(iter(obs))
    if trk not in obs:
        raise SystemExit(f"track {trk} not in {path}")
    return trk, obs[trk]


def _arc(obs, cfg):
    from .orbit import Arc
    return Arc([o["mjd"] for o in obs], [o["ra"] for o in obs], [o["dec"] for o in obs], cfg["orbit"]["sigma"],
               [o["stn"] or cfg["site"] for o in obs])


def _fit(arc, cfg, quiet=False):
    from . import orbit
    t = time.time()
    o = orbit.fit(arc, cfg["orbit"]["r_min"], cfg["orbit"]["r_max"])
    if o is None:
        raise SystemExit("no bound orbit fits these observations")
    if not quiet:
        e, h = o.elements(), orbit.helio_elements(o.x0, o.v0, o.t0)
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


def cmd_link(a, cfg, quiet=False):
    from .link import link_detections
    box, t, tag = _region(a)
    p = dict(cfg["link"])
    for k, v in (("dist_min", a.dist and a.dist[0]), ("dist_max", a.dist and a.dist[1]), ("dtmax", a.dtmax), ("nmin", a.min_nights)):
        if v:
            p[k] = v
    rows = catalog.orphans(box)
    d = catalog.detections(rows)
    t0 = time.time()
    links = link_detections(d, (box[0] + box[1]) / 2, (box[2] + box[3]) / 2, cfg["site"], **p)
    edge = 0
    if t:
        core = [l for l in links if tiles.in_core(t, l["ra"], l["dec"])]
        edge, links = len(links) - len(core), core
    doc = dict(orbitsift=__version__, tile=t, box=box, site=cfg["site"], params=p, n_orphans=len(rows),
               n_detections=len(d["ra"]), nights=int(len(np.unique(d["night"]))), seconds=round(time.time() - t0, 1),
               edge_links_dropped=edge, links=links)
    print(f"{tag}: {len(d['ra'])} detections, {doc['nights']} nights -> {len(links)} links "
          f"(>= 5 nights: {sum(l['nights'] >= 5 for l in links)}) in {doc['seconds']} s")
    _dump(doc, a.output or f"{tag}_links.json")
    return doc


def _vet_table(doc):
    print(" #  nights  dist   rms\"   V     RA        Dec      result")
    for k, l in enumerate(doc["links"]):
        v = l["vet"]
        why = [w for w in ("miss", "crtrail", "intra", "static", "kepler") if v.get(f"veto_{w}")]
        res = "SURVIVES" if v["survives"] else ("veto " + ",".join(why) if why else "static check failed (TAP)")
        if v.get("known"):
            res += "  known nearby: " + ", ".join(f"{n} ({d:.0f}\")" for n, d, _ in v["known"][:3])
        print(f"{k:2d}  {l['nights']:5d}  {l['dist_au']:5.0f}  {l['rms']:.3f}  {l['V']:4.1f}  {l['ra']:9.4f} {l['dec']:+8.4f}  {res}")


def cmd_vet(a, cfg, doc=None, out=None):
    from . import vet
    if doc is None:
        doc = json.load(open(a.links))
    vet.vet(doc, cfg["site"], static=not a.no_static, kepler=not a.no_kepler, ident=a.ident, **cfg["vet"])
    _vet_table(doc)
    print(f"{doc['vetted']['survivors']} of {len(doc['links'])} links survive")
    _dump(doc, out or a.output or str(Path(a.links).with_name(Path(a.links).stem.replace("_links", "") + "_vet.json")))
    return doc


def cmd_fit(a, cfg):
    from . import orbit
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    out = dict(trk=trk, orbit=o.to_dict())
    if a.samples:
        S = orbit.sample(arc, o, a.samples)
        el = np.array([[orbit.elements(s[:3], s[3:])[k] for k in ("a", "e", "i")] for s in S])
        pct = {k: np.percentile(el[:, j], [5, 50, 95]).round(3).tolist() for j, k in enumerate(("a", "e", "i"))}
        print(f"  {len(S)} samples, barycentric 5/50/95%: a {pct['a']}  e {pct['e']}  i {pct['i']}")
        out.update(samples=np.round(S, 10).tolist(), samples_frame=[o.frame, o.center], sample_percentiles=pct)
    _dump(out, a.output or f"{trk}_orbit.json")


def cmd_precover(a, cfg):
    from . import orbit, precovery
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    S = orbit.sample(arc, o, a.samples)
    p = dict(cfg["precovery"])
    res = precovery.search(arc, S, _mags(obs), cfg["site"], max_tiles=a.max_tiles, **p)
    print(f"{len(res['candidates'])} candidates; best:")
    for c in res["candidates"][:10]:
        print(f"  {c['exposure']}  {c['band']}  {c['mag']:.2f}  n={c['n']}  rms {c['rms']:.3f}\"  a {c['elements']['a']:.1f}")
    _dump(dict(trk=trk, orbit=o.to_dict(), **res), a.output or f"{trk}_precovery.json")


def cmd_forced(a, cfg):
    from . import images, orbit
    trk, obs = _obs(a.obs, a.trk)
    arc = _arc(obs, cfg)
    o = _fit(arc, cfg)
    S = orbit.sample(arc, o, a.samples)
    f = cfg["forced"]
    start, end = a.start or f["start"], a.end or f["end"] or str(np.datetime64("today"))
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
            r, st = images.measure(p, pred)
        except Exception as e:
            r, st = dict(file=p.name, err=repr(e)), None
        r["validation"] = any(abs(x["mjd"] - r.get("mid", 0)) < 30 / 86400 for x in rep)
        r["accepted"] = bool(not r.get("err") and not r["validation"] and r.get("snr_fit", 0) >= (a.min_snr or f["min_snr"])
                             and r.get("dmah_psf", 99) <= 3 and 0.6 < r.get("s_ratio", 0) < 1.6 and r.get("stars", {}).get("n", 0) >= 3)
        R.append(r)
        if st:
            stamps.append((st, f"{r['date_obs'][:10]} {r['filt']} S/N {r.get('snr_fit', 0):.0f}" + (" (val)" if r["validation"] else "")))
        print(f"  {r['file']:40s} {r.get('filt', ''):2s} S/N {r.get('snr_fit', float('nan')):5.1f}  offset {np.round(r.get('offset', [np.nan] * 2), 2)}"
              f"  {'VALIDATION' if r['validation'] else 'accepted' if r['accepted'] else r.get('err', '')}")
    val = [r for r in R if r["validation"] and "offset" in r]
    if val:
        off = np.array([r["offset"] for r in val])
        print(f"validation on {len(val)} reported detections: rms offset {np.sqrt(np.mean(off ** 2)):.3f}\" per coordinate")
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
    _dump(dict(trk=trk, orbit=o.to_dict(), measurements=R), a.output or f"{trk}_forced.json")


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
        o = _fit(arc, cfg)
        X, t0, name = orbit.sample(arc, o, a.clones + 1), o.t0, trk
    print(f"integrating {len(X)} particles for {a.kyr:g} kyr (Sun + 4 giants)...")
    R = dynamics.libration(t0, X, a.kyr)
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
    _dump(dict(name=name, t0_jd_tdb=t0, summary=s, clones=R["clones"]), a.output or f"{name}_libration.json")


def cmd_export(a, cfg):
    c = cfg["ades"]
    submitter = a.submitter or c["submitter"]
    observers = [x.strip() for x in a.observers.split(",")] if a.observers else c["observers"]
    measurers = [x.strip() for x in a.measurers.split(",")] if a.measurers else (c["measurers"] or None)
    doc = json.load(open(a.input))
    tel = dict(design=c["design"], aperture=c["aperture"], detector=c["detector"])
    blocks = []
    if "links" in doc:
        sel = [int(x) for x in a.links.split(",")] if a.links else [k for k, l in enumerate(doc["links"]) if l.get("vet", {}).get("survives")]
        if not sel:
            raise SystemExit("no surviving links to export (choose some with --links)")
        by_stn = {}
        for n, k in enumerate(sel, a.first):
            l = doc["links"][k]
            trk = f"{c['trksub_prefix']}{n:04d}"
            meas = catalog.measurements(l["ids"])
            et = catalog.exptimes([m["exposure"] for m in meas])
            for m in meas:
                stn = catalog.STATIONS.get(m["exposure"][:3], doc["site"])
                mid = float(m["mjd"]) + et[m["exposure"]] / 2 / 86400       # NSC mjd = exposure start
                by_stn.setdefault(stn, []).append(ades.row(
                    trk, mid, float(m["ra"]), float(m["dec"]), max(float(m["raerr"]), 0.05), max(float(m["decerr"]), 0.05),
                    float(m["mag_auto"]), float(m["magerr_auto"]), m["filter"].lower(), stn))
            print(f"{trk} = link {k}")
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
            raise SystemExit("no accepted measurements (set \"accepted\": true on the ones to export)")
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
                             m["filt"], cfg["site"], "Gaia3") for m in ms]
            blocks.append((ades.header(submitter, list(obsr), measurers, cfg["site"], comment=comment, **tel), rows))
    else:
        raise SystemExit(f"{a.input}: not a vet or forced output file")
    ades.write(a.output, blocks)
    print(f"wrote {a.output}: {sum(len(r) for _, r in blocks)} observations in {len(blocks)} block(s)")
    if a.validate:
        print(ades.validate(a.output, a.email or c["email"], a.obj_type))
    print("Review the file before submitting it yourself (see README, 'Reporting to the MPC').")


def cmd_run(a, cfg):
    out = Path(a.outdir)
    a.output = str(out / f"{tiles.tile(*a.tile)['id']}_links.json")
    doc = cmd_link(a, cfg)
    a.links = a.output
    a.output = None
    cmd_vet(a, cfg, doc, str(out / f"{doc['tile']['id']}_vet.json"))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orbitsift", description="Find slow moving Solar System objects (TNOs, Neptune Trojans, "
                                 "distant planets) in NSC DR2 and archival DECam images.")
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--config", help="TOML settings file (default: ./orbitsift.toml if present)")
    ap.add_argument("--cache-dir", help="where downloaded catalogue tiles, archive queries and CCDs are kept")
    ap.add_argument("--site", help="MPC observatory code of the images (default W84 = DECam)")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def region(p):
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument("--tile", nargs=2, type=float, metavar=("RA", "DEC"), help="the 1x1 deg tile containing RA, DEC")
        g.add_argument("--box", nargs=4, type=float, metavar=("RA0", "RA1", "DEC0", "DEC1"), help="any RA/Dec box [deg]")

    def link_opts(p):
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

    p = sub.add_parser("fetch", help="download and cache NSC DR2 single-night objects and exposures of a region")
    region(p)
    p.set_defaults(fn=cmd_fetch)
    p = sub.add_parser("link", help="link single-night objects across nights into candidate movers")
    region(p)
    link_opts(p)
    p.add_argument("-o", "--output", help="output JSON (default <tile>_links.json)")
    p.set_defaults(fn=cmd_link)
    p = sub.add_parser("vet", help="apply the vetoes (missing nights, cosmic rays, trails, static, Kepler) to links")
    p.add_argument("links", help="output of 'link'")
    vet_opts(p)
    p.add_argument("-o", "--output", help="output JSON (default <tile>_vet.json)")
    p.set_defaults(fn=cmd_vet)
    p = sub.add_parser("fit", help="fit a barycentric orbit to ADES observations")
    obs_opts(p, 0)
    p.add_argument("-o", "--output", help="output JSON (default <trk>_orbit.json)")
    p.set_defaults(fn=cmd_fit)
    p = sub.add_parser("precover", help="search NSC DR2 for earlier/later detections of an object")
    obs_opts(p)
    p.add_argument("--max-tiles", type=int, default=40, help="max catalogue tiles to download (default 40)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_precovery.json)")
    p.set_defaults(fn=cmd_precover)
    p = sub.add_parser("forced", help="forced PSF measurements on archival DECam CCDs at the predicted positions")
    obs_opts(p)
    p.add_argument("--max-ext", type=float, help="use dates when the 95%% position cloud is < 2 x this [arcsec] (default 13)")
    p.add_argument("--start", help="first date (default 2012-09-01)")
    p.add_argument("--end", help="last date (default today)")
    p.add_argument("--min-snr", type=float, help="S/N cut for 'accepted' (default 5)")
    p.add_argument("--download-dir", help="where CCDs are stored (default <cache>/ccd)")
    p.add_argument("--plot", action="store_true", help="save a stamp montage (needs matplotlib)")
    p.add_argument("-o", "--output", help="output JSON (default <trk>_forced.json)")
    p.set_defaults(fn=cmd_forced)
    p = sub.add_parser("libration", help="N-body test for Neptune-Trojan libration (orbit clones)")
    p.add_argument("obs", nargs="?", help="ADES PSV file (orbit is fitted, clones drawn from its uncertainty)")
    p.add_argument("--trk", help="track id if the file holds several")
    p.add_argument("--elements", nargs=6, type=float, metavar=("A", "E", "I", "NODE", "PERI", "M"),
                   help="heliocentric ecliptic J2000 elements instead of observations [AU, deg]")
    p.add_argument("--epoch", type=float, help="epoch of --elements (JD TDB)")
    p.add_argument("--kyr", type=float, default=100.0, help="integration length [kyr] (default 100)")
    p.add_argument("--clones", type=int, default=20, help="clones besides the nominal orbit (default 20)")
    p.add_argument("--plot", action="store_true", help="save lambda_rel vs time (needs matplotlib)")
    p.add_argument("-o", "--output", help="output JSON")
    p.set_defaults(fn=cmd_libration)
    p = sub.add_parser("export-ades", help="write vetted links or accepted forced measurements as ADES PSV")
    p.add_argument("input", help="output of 'vet' or 'forced'")
    p.add_argument("-o", "--output", required=True, help="PSV file to write")
    p.add_argument("--links", help="comma-separated link numbers to export (default: all survivors)")
    p.add_argument("--first", type=int, default=1, help="number of the first trkSub (default 1)")
    p.add_argument("--submitter", help="submitter name, e.g. 'J. Smith' (default from config)")
    p.add_argument("--observers", help="comma-separated observer names (default: config, or the FITS OBSERVER keyword)")
    p.add_argument("--measurers", help="comma-separated measurer names (default: the submitter)")
    p.add_argument("--validate", action="store_true", help="check the file with the MPC validator (nothing is submitted)")
    p.add_argument("--email", help="e-mail address the MPC validator requires (default from config)")
    p.add_argument("--obj-type", default="TNO", help="object type for the validator (default TNO)")
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("run", help="fetch + link + vet one tile")
    p.add_argument("--tile", nargs=2, type=float, required=True, metavar=("RA", "DEC"), help="the 1x1 deg tile containing RA, DEC")
    p.add_argument("--box", default=None, help=argparse.SUPPRESS)
    link_opts(p)
    vet_opts(p)
    p.add_argument("--outdir", default=".", help="output directory (default .)")
    p.set_defaults(fn=cmd_run)

    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    if a.cache_dir:
        cfg["cache_dir"] = a.cache_dir
    if a.site:
        cfg["site"] = a.site
    config.apply(cfg)
    if a.cmd == "libration" and not a.obs and not (a.elements and a.epoch):
        ap.error("libration needs an ADES file or --elements with --epoch")
    try:
        a.fn(a, cfg)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
