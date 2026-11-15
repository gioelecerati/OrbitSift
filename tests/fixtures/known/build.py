"""Builds known_check.json for tests/test_known_check.py (needs the network once; public data only).

Theirs (real, public): today's MPC Distant.txt line of 2018 GT15 (a one-opposition TNO, 10 rows over 32 days in 2018)
and of a few other designated objects, its published astrometry (MPC get-obs) and the MPC site constants of its
stations. Ours (synthetic): an orbit on the line of variations of 2018 GT15's own rows (several sigma from the MPC
nominal, so the MPC orbit is far off 4-6 years later) observed on 6 nights in 2022-2024 from W84 with 0.1" noise.

    python tests/fixtures/known/build.py PATH/TO/Distant.txt
"""
import json
import sys
from pathlib import Path

import numpy as np

from orbitsift import known, lov, orbit

TARGET = "2018 GT15"
OUT = Path(__file__).with_name("known_check.json")
lines = {ln[166:194].strip(): ln.rstrip("\n") for ln in open(sys.argv[1]) if len(ln) > 200}
rows = known.get_obs(TARGET)
T = known.their_rows(rows)                                  # downloads the MPC site list once for stations not built in
arc = orbit.Arc([t["mjd"] for t in T], [t["ra"] for t in T], [t["dec"] for t in T], 0.2, np.array([t["stn"] for t in T], object))
o = orbit.fit(arc, 15.0, 200.0)
L = lov.LOV(arc, o)
node = max(L.nodes, key=lambda d: d["s"])                    # the far end of the LOV: still fits their rows
mj = np.array([d + h for d in (59660.2, 59675.2, 60030.2, 60045.2, 60400.2, 60415.2) for h in (0.0, 0.03)])   # 2022-24
jd, ob = orbit.observer(mj, "W84")
ra, de = orbit.radec(node["x"], node["v"], arc.t0, jd, ob)
rng = np.random.default_rng(7)
ours = dict(mjd=mj.tolist(), ra=(ra[0] + rng.normal(0, 0.1, len(mj)) / 3600 / np.cos(np.radians(de[0]))).tolist(),
            dec=(de[0] + rng.normal(0, 0.1, len(mj)) / 3600).tolist(), sigma=0.1, site="W84")
C = known.mpc_orbits([sys.argv[1]])
k = list(C["desig"]).index(TARGET)
rm, dm = known._radec_own(C["X"][k:k + 1], C["epoch"][k:k + 1], (jd + 69.184 / 86400)[None], ob[None])
print("MPC orbit of", TARGET, "at our rows: %.0f-%.0f arcsec off" % tuple(np.percentile(lov._sep(rm[0], dm[0], ra[0], de[0]), [0, 100])))
ao = orbit.Arc(mj, ours["ra"], ours["dec"], 0.1)
P = known.screen_epochs(orbit.fit(ao, 15.0, 200.0), orbit.sample(ao, orbit.fit(ao, 15.0, 200.0), 41), ao, C)
print("screened:", [(p["name"], p["A"], p["B"], p["C"]) for p in P])
decoys = [p["name"] for p in P if p["name"] != TARGET][:3] + ["(136199) Eris", "(50000) Quaoar"]
keep = {"ra", "dec", "obstime", "stn", "rmsra", "rmsdec", "mag", "band", "astcat", "mode", "Obstype", "disc"}
sites = {t["stn"]: list(orbit.site_constants(t["stn"])) for t in T}
OUT.write_text(json.dumps(dict(
    about="Public MPC data of designated objects (Distant.txt lines and get-obs rows of 2018 GT15) and a synthetic 'our' "
          "arc built by build.py; no data of undesignated objects.",
    distant=[lines[TARGET]] + [lines[d] for d in decoys], getobs={TARGET: [{k_: r.get(k_) for k_ in keep} for r in rows]},
    sites=sites, ours=ours), indent=1) + "\n")
print("wrote", OUT, "decoys", decoys)
