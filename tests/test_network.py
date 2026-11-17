"""Tests against the live services; run with ``pytest -m network``."""
import json

import numpy as np
import pytest

from orbitsift import catalog, known, orbit, tiles

pytestmark = pytest.mark.network


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))


def test_fetch_small_box():
    box = [18.5, 18.6, -7.6, -7.5]
    rows = catalog.orphans(box)
    assert rows and {"id", "ra", "dec", "mjd", "gaia", "ls"} <= set(rows[0])
    d = catalog.detections(rows)
    assert 0 < len(d["ra"]) <= len(rows)
    ex = catalog.exposures(box, margin=0.5)
    assert len(ex["mjd"]) and np.nanmedian(ex["depth"]) > 21
    assert len(tiles.nights_covering(ex, 18.55, -7.55)[0]) > 4


def test_sb_ident_finds_known_tno():
    # 2014 QX441, NSC DR2 detection of 2018-09-08 (DECam)
    out = known.identify(18.5171, -7.58594, 58369.2137, "W84", half_width=0.1, max_dist=600, allow=True)
    assert any("QX441" in name for name, _, _ in out)


def test_2011_mv11_from_horizons_positions():
    """Fit Horizons astrometry of 2011 MV11 over 2016-2018: elements close to JPL's (a 60.5, e 0.391, i 14.48)."""
    mjd = np.array([57580.0, 57600, 57640, 57940, 57970, 58000, 58300, 58340, 58380])
    eph = known.horizons("2011 MV11;", mjd)
    fit = orbit.fit(orbit.Arc(mjd, eph[:, 0], eph[:, 1], 0.15), r_max=80)
    h = orbit.helio_elements(fit.x0, fit.v0, fit.t0)
    assert fit.rms < 0.15
    assert abs(h["a"] - 60.5) < 2 and abs(h["e"] - 0.391) < 0.02 and abs(h["i"] - 14.48) < 0.1


def test_cross_tile_block_adds_nights_of_2015_vu207(tmp_path, monkeypatch):
    """L4 Neptune Trojan 2015 VU207 in tile 037-28 (2016-2017): the tile alone links it on 7 nights; the 3x3 block
    (link --blocks 3) on 9, all within 0.11" of JPL Horizons. Downloads ~18 MB of NSC DR2, runs ~5 min."""
    from orbitsift import cli
    monkeypatch.chdir(tmp_path)
    ids = {"143669_14091", "143669_16034", "143669_16369", "143670_14009", "144181_15059"}
    for n, want in ((1, 7), (3, 9)):
        assert cli.main(["link", "--tile", "37.44", "-27.78", "--blocks", str(n), "-o", f"b{n}.json"]) == 0
        links = json.load(open(f"b{n}.json"))["links"]
        assert max(l["nights"] for l in links if ids & set(l["ids"])) == want


def test_sb_ident_second_pass_is_exact():
    """The two-pass sb_ident (numerical integration, a > 5.5 AU) puts 2014 QX441 within 1" of its NSC DR2 detection."""
    out = known.identify(18.5171, -7.58594, 58369.2137, "W84", half_width=0.1, max_dist=600, two_pass=True, allow=True)
    assert any("QX441" in name and d < 1.0 for name, d, _ in out)


def test_sbdb_screen_finds_2014_qx441():
    """The inverse SBDB screen on the clones of 2014 QX441's 12-day NSC DR2 arc (benchmarks fixture) names it."""
    from pathlib import Path
    a = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures" / "qx441_arc.json").read_text())
    arc = orbit.Arc(a["mjd"], a["ra"], a["dec"], 0.1)
    o = orbit.fit(arc)
    hits = known.screen(orbit.sample(arc, o, 51), o.t0, known.sbdb_outer(refresh=True))
    assert any("QX441" in h["name"] for h in hits)


def test_forward_check_finds_2014_qx441_in_2025():
    """The forward check of 2014 QX441's 12-day 2018 arc, at 2025-10-12, finds it first inside the clone cloud."""
    from pathlib import Path
    a = json.loads((Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures" / "qx441_arc.json").read_text())
    arc = orbit.Arc(a["mjd"], a["ra"], a["dec"], 0.1)
    o = orbit.fit(arc)
    f = known.forward(orbit.sample(arc, o, 51), o.t0, 60950.0, allow=True)
    assert "QX441" in f["known"][0][0] and f["known"][0][1] < f["ext99_arcsec"]
