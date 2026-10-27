"""Quickstart: the whole catalogue chain on one public tile, from Python (needs internet, ~5 min).

Tile RA 18-19 deg, Dec -8..-7 deg: NSC DR2 has 41 nights of DECam data there, and the known TNO
2014 QX441 (V ~21, 37 AU) was caught on 5 nights in September 2018. Expected: 2 links, the 5-night one
survives every veto and JPL identifies it as 2014 QX441. Same as ``orbitsift run --tile 18.5 -7.5 --ident``.
"""
from orbitsift import catalog, link, tiles, vet

t = tiles.tile(18.5, -7.5)
rows = catalog.orphans(t["box"])                 # single-night NSC objects (cached after the first run)
d = catalog.detections(rows)                     # shape/flag cuts + Gaia / Legacy Survey static veto
print(f"tile {t['id']}: {len(rows)} single-night objects, {len(d['ra'])} after cuts, {len(set(d['night']))} nights")

params = dict(dist_min=30.0, dist_max=150.0, dtmax=40.0, nmin=4)
ra0, dec0 = (t["box"][0] + t["box"][1]) / 2, (t["box"][2] + t["box"][3]) / 2
links = [l for l in link.link_detections(d, ra0, dec0, "W84", **params) if tiles.in_core(t, l["ra"], l["dec"])]
print(f"{len(links)} links")

doc = dict(tile=t, box=t["box"], site="W84", params=params, links=links)
vet.vet(doc, ident=True)                         # local vetoes, static TAP check, Kepler test, JPL sb_ident
for l in links:
    v = l["vet"]
    known = ", ".join(n for n, _, _ in v.get("known", [])[:2])
    print(f"{l['nights']} nights, {l['dist_au']:.0f} AU, rms {l['rms']:.3f}\", V {l['V']:.1f}: "
          f"{'SURVIVES' if v['survives'] else 'vetoed'}" + (f" (known nearby: {known})" if known else ""))
