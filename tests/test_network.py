"""Tests against the live services; run with ``pytest -m network``."""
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
    out = known.identify(18.5171, -7.58594, 58369.2137, "W84", half_width=0.1, max_dist=600)
    assert any("QX441" in name for name, _, _ in out)


def test_2011_mv11_from_horizons_positions():
    """Fit Horizons astrometry of 2011 MV11 over 2016-2018: elements close to JPL's (a 60.5, e 0.391, i 14.48)."""
    mjd = np.array([57580.0, 57600, 57640, 57940, 57970, 58000, 58300, 58340, 58380])
    eph = known.horizons("2011 MV11;", mjd)
    fit = orbit.fit(orbit.Arc(mjd, eph[:, 0], eph[:, 1], 0.15), r_max=80)
    h = orbit.helio_elements(fit.x0, fit.v0, fit.t0)
    assert fit.rms < 0.15
    assert abs(h["a"] - 60.5) < 2 and abs(h["e"] - 0.391) < 0.02 and abs(h["i"] - 14.48) < 0.1
