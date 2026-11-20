"""Rubin public alerts, end to end: link a Rubin-discovered TNO and get its designation back (needs internet, ~1 min).

Tile RA 329-330, Dec -13..-12. 2025 MQ350 (a 39 au, i 14 deg; discovered by Rubin in 2025, 74-day arc) crossed it in
June-July 2026 at i = 22.8, once a night on four nights. Its MPC orbit was 9" off by then, so Rubin's alerts carry these
four detections with no object attached, and four single detections make no tracklet for Rubin's own linker. Expected:
1245 DiaSources in the tile box, 778 single-night detections on 5 nights, 1 link (4 nights, rms 0.02"), and the
known-object check names it: 2025 MQ350, joint fit of the 4 alert rows with its 27 published rows at 0.19" rms.

Three services are asked: the Fink broker (one cone at the tile cell's centre, then the public ids of the cell's
multi-detection objects), the MPC's orbit file Distant.txt, and MPC get-obs for the designation that links. The same
with the command line:

    orbitsift rubin --tile 329.5 -12.5 --start 2026-06-20 --end 2026-07-20 -o rubin
    orbitsift --site X05 link --tile 329.5 -12.5 --rows rubin -o links.json
    orbitsift export-ades links.json --links 0 -o link0.psv --submitter "YOUR NAME" --observers "Rubin Observatory"
    orbitsift known-check link0.psv
"""
from orbitsift import catalog, known, link, orbit, rubin, tiles

t = tiles.tile(329.5, -12.5)
T = rubin.alerts(t, "2026-06-20", "2026-07-20")            # DiaSource columns of the tile box (cached after the first run)
rows = rubin.orphans(T)                                    # the standard rows: positive, unflagged, single-night, not known to Rubin
ex = rubin.exposures(T)                                    # the exposure table rebuilt from the detections (not used by this linker)
d = catalog.detections(rows, fwhm_range=(0.0, 99.0))       # Rubin's seeing goes below DECam's 0.7" floor
print(f"tile {t['id']}: {len(T['ra'])} DiaSources, {len(d['ra'])} single-night detections on {len(set(d['night']))} nights, "
      f"{len(ex['name'])} detector exposures")

links = [l for l in link.link_detections(d, 329.5, -12.5, rubin.SITE) if tiles.in_core(t, l["ra"], l["dec"])]
by = {r["id"]: r for r in rows}
C = known.mpc_orbits([known.mpc_file("Distant.txt")])      # every MPC orbit beyond Jupiter (2 MB, once a day)
for l in links:
    r = [by[i] for i in l["ids"]]
    arc = orbit.Arc([float(x["mid"]) for x in r], [float(x["ra"]) for x in r], [float(x["dec"]) for x in r], 0.15, [rubin.SITE] * len(r))
    res = known.check(arc, C, log=lambda *a: None)         # at the designated objects' own dates; get-obs by designation only
    j = res["pairs"][0].get("joint", {}) if res["matches"] else {}
    print(f"{l['nights']} nights, rms {l['rms']:.3f}\", V {l['V']:.1f}: " + (f"known: {res['matches'][0]} (joint fit {j['used']}/{j['count']} "
          f"rows, rms {j['rms']}\")" if res["matches"] else "no designated object found (a candidate, not an object: AGENTS.md)"))
