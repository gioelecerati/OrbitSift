"""Offline benchmark and golden-output check.

    python benchmarks/run.py                  # every case: time + compare with benchmarks/golden
    python benchmarks/run.py link vet -r 3    # some cases, best of 3
    python benchmarks/run.py --update         # rewrite the golden files (only from a trusted version)
    ORBITSIFT_SRC=/old/checkout/src python benchmarks/run.py   # time another source tree, same golden files

Inputs are real NSC DR2 data cached in benchmarks/fixtures/cache (the quickstart tile 18.5 -7.5 and the
tiles that the 2014 QX441 precovery touches), copied to a fresh temporary cache for every run, so no
network is used. Outputs are compared exactly (floats bit for bit; large arrays by SHA-256).
"""
import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("ORBITSIFT_SRC") or str(HERE.parent / "src"))
os.environ["ORBITSIFT_CACHE"] = tempfile.mkdtemp(prefix="orbitsift-bench-")

from orbitsift import catalog, images, link, net, orbit, precovery, tiles, vet  # noqa: E402

GOLDEN = HERE / "golden"
TILE = tiles.tile(18.5, -7.5)
PARAMS = dict(dist_min=30.0, dist_max=150.0, dtmax=40.0, nmin=4)
CASES = {}
PRIVATE = {"link_dense", "precovery_search", "precovery_search_warm"}   # outputs may hold unreported movers: golden = SHA-256 only


def case(f):
    """A case does its setup and returns the function to time; that function returns the output."""
    CASES[f.__name__] = f
    return f


def fresh_cache():
    d = Path(os.environ["ORBITSIFT_CACHE"])
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(HERE / "fixtures" / "cache", d)


def qx441():
    a = json.loads((HERE / "fixtures" / "qx441_arc.json").read_text())
    return orbit.Arc(a["mjd"], a["ra"], a["dec"], a["sigma"], a["site"]), a["mags"]


def two_seasons():
    """Synthetic TNO (a 45 AU, e 0.2, i 25 deg), 7 nights over two oppositions, 0.05" noise."""
    rng = np.random.default_rng(45)
    t0 = 2458000.5
    s = orbit.state_from_elements(45.0, 0.2, 25.0, 80.0, 40.0, 10.0, t0)
    mjd = 58000 + np.array([0, 1, 30, 60, 365, 366, 395.0])
    ra, dec = orbit.predict(s, t0, mjd)
    return orbit.Arc(mjd, ra[0] + rng.normal(0, 0.05, 7) / 3600 / np.cos(np.radians(dec[0])),
                     dec[0] + rng.normal(0, 0.05, 7) / 3600, 0.05)


def samples():
    """The 1000 ranging samples of QX441 (= the orbit_sample output, golden hash checked)."""
    return np.load(HERE / "fixtures" / "qx441_samples.npy")


@case
def catalog_tile():
    return lambda: catalog.detections(catalog.orphans(TILE["box"]))


@case
def link_tile():
    d = catalog.detections(catalog.orphans(TILE["box"]))
    ra0, dec0 = (TILE["box"][0] + TILE["box"][1]) / 2, (TILE["box"][2] + TILE["box"][3]) / 2
    return lambda: link.link_detections(d, ra0, dec0, "W84", **PARAMS)


@case
def link_dense():
    """Tile 018-07: 57 nights, 17 links."""
    t = tiles.tile(18.5, -6.5)
    d = catalog.detections(catalog.orphans(t["box"]))
    return lambda: link.link_detections(d, (t["box"][0] + t["box"][1]) / 2, (t["box"][2] + t["box"][3]) / 2, "W84", **PARAMS)


@case
def vet_tile():
    links = [l for l in json.loads((GOLDEN / "link_tile.json").read_text()) if tiles.in_core(TILE, l["ra"], l["dec"])]
    doc = dict(tile=TILE, box=TILE["box"], site="W84", params=PARAMS, links=links)
    catalog.orphans(TILE["box"]), catalog.exposures(TILE["box"])
    return lambda: vet.vet(copy.deepcopy(doc), static=False)["links"]


@case
def orbit_fit():
    a1, _ = qx441()
    a2 = two_seasons()
    return lambda: [orbit.fit(a1).to_dict(), orbit.fit(a2).to_dict()]


@case
def orbit_sample():
    arc, _ = qx441()
    o = orbit.fit(arc)
    return lambda: orbit.sample(arc, o, 1000)


@case
def predict_cloud():
    arc, _ = qx441()
    S = samples()
    box = precovery.track_box(S, arc.t0)
    ex = catalog.exposures(box, margin=0.0)
    mid = ex["mjd"] + ex["exptime"] / 2 / 86400
    return lambda: orbit.predict(S[:300], arc.t0, mid)


@case
def precovery_search():
    arc, mags = qx441()
    S = samples()
    return lambda: precovery.search(arc, S, mags, max_tiles=8, log=lambda *a: None)


@case
def precovery_search_warm():
    """Same search, second run (tiles already parsed)."""
    arc, mags = qx441()
    S = samples()
    run = lambda: precovery.search(arc, S, mags, max_tiles=8, log=lambda *a: None)
    run()
    return run


@case
def archive_targets():
    """images.ccd_targets for QX441 over 2012-2019 against a fake archive (0.2 s per query, deterministic
    rows), so the query pattern and the target selection are timed without the network."""
    arc, _ = qx441()
    S = samples()
    real = net.fetch

    def fake(url, data=None, headers=None, timeout=None, retries=None):
        from urllib.parse import parse_qs, urlsplit
        q = parse_qs(urlsplit(url).query)
        ra, dec = (float(x) for x in q["POS"][0].split(","))
        rng = np.random.default_rng(int(abs(ra * 1e5 + dec * 1e3)))
        rows = []
        for e in range(60):                                         # 60 exposures x 62 CCDs around the position
            t = 56200 + rng.uniform(0, 2600)
            date = str(np.datetime64("1858-11-17") + np.timedelta64(int(t * 86400), "s"))
            for h in range(62):
                rows.append(dict(archive_filename=f"/net/c4d_{e:03d}_{int(t)}_ooi_r_v1.fits.fz", hdu_idx=h, md5sum=f"{e}-{h}",
                                 file_dateobs=date, ra_center=ra + rng.uniform(-0.6, 0.6), dec_center=dec + rng.uniform(-0.6, 0.6),
                                 file_release_date="2019-01-01", instrument="decam", filter="r DECam", exposure=90.0))
        time.sleep(0.2)
        return json.dumps([{"RESULTS": {}}] + rows).encode()

    def run():
        net.fetch = fake
        try:
            return images.ccd_targets(S, arc.t0, 56170.0, 58800.0, today="2026-01-01")
        finally:
            net.fetch = real
    return run


def canon(x):
    """JSON-able form; float arrays above 4096 values as SHA-256 of their bytes."""
    if isinstance(x, np.ndarray):
        if x.size > 4096:
            return dict(sha256=hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest(), shape=list(x.shape),
                        dtype=str(x.dtype))
        return canon(x.tolist())
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cases", nargs="*", help=f"default: all ({', '.join(CASES)})")
    ap.add_argument("-r", "--repeat", type=int, default=1, help="runs per case (best time is reported)")
    ap.add_argument("--update", action="store_true", help="write the outputs as the new golden files")
    a = ap.parse_args()
    import fixtures_bundle
    if not fixtures_bundle.complete():
        sys.exit("benchmark fixtures not present: see benchmarks/fixtures_bundle.py (the bundle is on Zenodo, doi:10.5281/zenodo.24568670)")
    bad = 0
    try:
        from orbitsift import _native
        print(f"native kernels: {'yes' if _native.lib else 'no (numpy)'}")
    except ImportError:
        print("native kernels: not in this version")
    for name in a.cases or CASES:
        times = []
        for _ in range(a.repeat):
            fresh_cache()
            run = CASES[name]()
            t = time.perf_counter()
            out = run()
            times.append(time.perf_counter() - t)
        got = json.dumps(canon(out), sort_keys=True)
        if name in PRIVATE:
            got = json.dumps(dict(sha256=hashlib.sha256(got.encode()).hexdigest()))
        path = GOLDEN / f"{name}.json"
        if a.update:
            path.write_text(got)
            status = "golden written"
        elif not path.exists():
            status = "NO GOLDEN"
        else:
            status = "identical" if got == path.read_text() else "DIFFERS"
            bad += status == "DIFFERS"
        print(f"{name:22s} {min(times):8.3f} s   {status}", flush=True)
    shutil.rmtree(os.environ["ORBITSIFT_CACHE"], ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
