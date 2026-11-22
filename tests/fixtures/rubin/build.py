"""Builds the fixtures of tests/test_rubin.py. Run once, with the network, after

    orbitsift rubin --tile 329.5 -12.5 --start 2026-06-20 --end 2026-07-20 -o rubin
    orbitsift --site X05 link --tile 329.5 -12.5 --rows rubin -o links.json
    orbitsift export-ades links.json --links 0 -o link0.psv --submitter S --observers O
    orbitsift known-check link0.psv

    python tests/fixtures/rubin/build.py CACHE_DIR SCHEMA_DIR

CACHE_DIR: the orbitsift cache of that run. SCHEMA_DIR: dp1.yaml and dp2.yaml of github.com/lsst/sdm_schemas
(python/lsst/sdm/schemas). Written next to this file:

fink_329-13_*.csv.gz    Fink's recorded answers (20 Nov 2026) for tile 329-13, public Rubin alerts of 25 Jun - 13 Jul 2026,
                        cut to the rows inside the tile box (1238 of the cone's 2254: the adapter drops the others anyway)
known.json              the MPC orbit lines of the objects the known-object check screens for the tile's link, 24 other
                        lines of Distant.txt, and the published astrometry of 2025 MQ350 (MPC get-obs, the fields used)
schema.json             the column names of the RSP tables the adapter reads, from the schema files (DP1, DP2)
synthetic_dp2_*.csv     SYNTHETIC rows in the DP2 column names (no real Rubin Science Platform data): one mover on five
                        nights, and one row for every rule of rubin.select
"""
import csv
import gzip
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

from orbitsift import known, orbit, rubin, tiles

HERE = Path(__file__).parent
NAME = "fink_329-13_2026-06-20_2026-07-20"
SCREENED = ("2025 MQ350", "1999 LB37", "2014 MA71", "2016 LS", "2025 OW344")


def alerts(cache):
    t = tiles.tile(329.5, -12.5)
    b = t["box"]
    raw = gzip.decompress((cache / "rubin" / f"{NAME}.csv.gz").read_bytes()).decode().splitlines()
    rows = list(csv.DictReader(raw))
    keep = [k for k, r in enumerate(rows) if (float(r["r:ra"]) - b[0]) % 360 <= b[1] - b[0] and b[2] <= float(r["r:dec"]) <= b[3]]
    (HERE / f"{NAME}.csv.gz").write_bytes(gzip.compress(("\n".join([raw[0]] + [raw[k + 1] for k in keep]) + "\n").encode(), mtime=0))
    objs = {rows[k]["r:diaObjectId"] for k in keep}
    src = gzip.decompress((cache / "rubin" / f"{NAME}_sources0.csv.gz").read_bytes()).decode().splitlines()
    col = next(csv.reader([src[0]])).index("r:diaObjectId")
    out = [src[0]] + [ln for ln in src[1:] if next(csv.reader([ln]))[col] in objs]
    (HERE / f"{NAME}_sources0.csv.gz").write_bytes(gzip.compress(("\n".join(out) + "\n").encode(), mtime=0))
    print("alerts:", len(keep), "of", len(rows), "cone rows;", len(out) - 1, "of", len(src) - 1, "source rows")


def mpc(cache):
    lines = (cache / "known" / "Distant.txt").read_text().splitlines()
    want = [ln for ln in lines if ln[166:194].strip() in SCREENED]
    assert len(want) == len(SCREENED), [ln[166:194] for ln in want]
    other = [ln for ln in lines if len(ln) >= 202 and ln not in want][::400]
    use = ("mode", "stn", "obstime", "ra", "dec", "rmsra", "rmsdec", "astcat")
    obs = {f.stem.replace("_", " "): [{k: r.get(k) for k in use} for r in json.loads(f.read_text())]      # every screened pair is fitted
           for f in sorted((cache / "known" / "getobs").glob("*.json"))}
    stn = {r["stn"] for rows in obs.values() for r in rows}                # the list lines of the stations in those rows
    codes = [ln for ln in (cache / "ObsCodes.html").read_text(errors="replace").splitlines() if ln[:3] in stn]
    (HERE / "known.json").write_text(json.dumps(dict(distant=want + other, getobs=obs, obscodes=codes), indent=0) + "\n")
    print("known:", len(want) + len(other), "orbit lines,", {d: len(r) for d, r in obs.items()}, "published rows")


def schema(d):
    out = {}
    for rel, tabs in (("dp1", ("DiaSource", "DiaObject", "CcdVisit")), ("dp2", ("DiaSource", "DiaObject", "VisitDetector"))):
        txt = (d / f"{rel}.yaml").read_text()
        out[rel] = {}
        for t in tabs:
            body = re.search(r"^- name: %s\n(.*?)(?=^- name: |\Z)" % t, txt, re.S | re.M).group(1).split("\n  constraints:")[0]
            cols = re.findall(r"^  - name: (\w+)", body.split("\n  indexes:")[0], re.M) or re.findall(r"^        ([A-Za-z_]\w*):", body, re.M)
            out[rel][t] = [c for c in cols if not re.match(r"[ugrizy]_", c)]
    (HERE / "schema.json").write_text(json.dumps(out) + "\n")
    print("schema:", {r: {t: len(c) for t, c in v.items()} for r, v in out.items()})


def synthetic():
    """A made-up tile at RA 40-41, Dec 5-6 (no real data): five nights, two detectors, one visit per night."""
    rng = np.random.default_rng(20261120)
    t0 = 2461250.5
    s = orbit.state_from_elements(44.0, 0.08, 6.0, 40.0, 200.0, 151.5, t0)[None]
    mjd = 61240.2 + np.array([0.0, 3.0, 7.0, 12.0, 20.0])
    ra, dec = (x[0] for x in orbit.predict(s, t0, mjd - rubin.TAI_UTC, rubin.SITE))
    centre = (float(np.round(ra.mean(), 1)), float(np.round(dec.mean(), 1)))
    cols = [c for c in rubin.COLUMNS if c not in rubin.RSP["dp2"]["missing"]]
    S, n = [], [0]

    def add(m, a, d, obj=None, flux=3000.0, **kw):
        n[0] += 1
        v = int(mjd.tolist().index(m)) + 1
        det = 94 if a < centre[0] else 95
        r = dict.fromkeys(cols, "")
        r.update(diaSourceId=str(9000000 + n[0]), diaObjectId=str(obj or 9000000 + n[0]), ssObjectId="0", visit=str(2026090100000 + v),
                 detector=str(det), band="r", midpointMjdTai=f"{m:.8f}", ra=f"{a:.9f}", dec=f"{d:.9f}", raErr="1.2e-05", decErr="1.2e-05",
                 x=f"{rng.uniform(100, 3900):.2f}", y=f"{rng.uniform(100, 3900):.2f}", psfFlux=f"{flux:.2f}", psfFluxErr="250.0", snr=f"{abs(flux) / 250:.2f}",
                 ixx="0.11", iyy="0.11", ixxPSF="0.10", iyyPSF="0.10", reliability="0.9", nDiaSources="1", **{k: "false" for k in rubin.FLAGS})
        r.update({k: str(x) for k, x in kw.items()})
        S.append(r)
    for m, a, d in zip(mjd, ra, dec):                                    # the mover
        add(m, a + rng.normal(0, 0.02) / 3600, d + rng.normal(0, 0.02) / 3600)
    for m in mjd:                                                        # single-night junk
        for _ in range(8):
            add(m, centre[0] + rng.uniform(-0.2, 0.2), centre[1] + rng.uniform(-0.1, 0.1), flux=float(rng.uniform(1500, 6000)))
    a, d = centre[0] + 0.05, centre[1] + 0.03
    for m in mjd[:3]:                                                    # a variable star: one diaObject on three nights
        add(m, a, d, obj=777, nDiaSources="3")
    add(mjd[1], centre[0] - 0.05, centre[1], flux=-3000.0, isNegative="true")           # a negative subtraction
    add(mjd[2], centre[0] - 0.06, centre[1], ssObjectId="123456789")                    # tied to a known object by Rubin
    add(mjd[3], centre[0] - 0.07, centre[1], pixelFlags_streakCenter="true")            # on a streak
    add(mjd[4], centre[0] - 0.08, centre[1], nDiaSources="4")                           # sources outside the queried period
    add(mjd[0], centre[0] - 0.09, centre[1], band="u")                                  # u band
    for name, rows, head in (("DiaSource", S, cols),):
        buf = io.StringIO()
        w = csv.DictWriter(buf, head, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        (HERE / f"synthetic_dp2_{name}.csv").write_text(buf.getvalue())
    D = [dict(visitId=str(2026090100000 + v + 1), detector=str(det), band="r", ra=f"{centre[0] + (det - 94.5) * 0.235:.6f}", dec=f"{centre[1]:.6f}",
              expMidptMJD=f"{m:.8f}", expTime="30.0", seeing="0.85", magLim="24.1") for v, m in enumerate(mjd) for det in (94, 95)]
    buf = io.StringIO()
    w = csv.DictWriter(buf, rubin.CCDVISIT, lineterminator="\n")
    w.writeheader()
    w.writerows(D)
    (HERE / "synthetic_dp2_VisitDetector.csv").write_text(buf.getvalue())
    print("synthetic:", len(S), "DiaSource rows,", len(D), "VisitDetector rows, tile centre", centre)


if __name__ == "__main__":
    alerts(Path(sys.argv[1]))
    mpc(Path(sys.argv[1]))
    schema(Path(sys.argv[2]))
    synthetic()
