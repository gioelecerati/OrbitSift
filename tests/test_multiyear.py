"""multiyear: row keys (F2), DES-style windows, tile boxes and the box lattice, the loader on a few hand-made rows, the
survey's observer; and, when the public fixture bundle is present (ORBITSIFT_MULTIYEAR_FIXTURE = its folder), the seed
tables of all 64 tiles and boxes against the survey's own (same rows, same order, gamma to 1e-9) and 0 duplicate keys."""
import csv
import gzip
import os
from pathlib import Path

import numpy as np
import pytest

from orbitsift import dense, multiyear as my, orbit

_FX = Path(__file__).parents[1] / "benchmarks" / "fixtures" / "multiyear"      # fixtures_bundle.py unpack of the multi-year bundle
BUNDLE = os.environ.get("ORBITSIFT_MULTIYEAR_FIXTURE") or (str(_FX) if (_FX / "MANIFEST.json").exists() else None)
REGIONS = [(3, 10, -6, -4), (17, 22, -4, 3)]          # the fixture: 49 tiles, 15 boxes of the pilot's lattice


def test_key_nsc_ids_keep_their_value():
    assert my.key1("108800_11497") == (108800 << 32) | 11497
    assert my.key1("c4d_170726_072831_7") is None
    d = dict(id=np.array(["108800_11497", "5_0"]), expname=np.array(["e"]), expi=np.array([0, 0]), ra=np.zeros(2), dec=np.zeros(2))
    assert my.key64(d).tolist() == [(108800 << 32) | 11497, 5 << 32]


def test_key_other_ids_follow_the_detection():
    """A d25-style id names a row of one file: the same detection in two files (different ids) gets one key; two
    detections with one id (two files) get two; every such key has the top bit set (never an NSC key)."""
    a = dict(id=np.array(["x_1", "x_2"]), expname=np.array(["c4d_a", "c4d_b"]), expi=np.array([0, 1]),
             ra=np.array([10.0, 10.0]), dec=np.array([-5.0, -5.0]))
    b = dict(a, id=np.array(["x_7", "x_1"]))                         # same detections, ids from another file
    c = dict(a, ra=np.array([10.0, 10.0 + 1e-12]))                   # second row moved by 1e-12 deg
    ka, kb, kc = my.key64(a), my.key64(b), my.key64(c)
    assert (ka == kb).all() and ka[0] != ka[1] and kc[0] == ka[0] and kc[1] != ka[1]
    assert (ka >> np.uint64(63) == 1).all()


def test_des_windows_and_production():
    assert my.WINDOWS == dict(gmin=1 / 80, gmax=1 / 25, dtmax=120.0, k=64, nmin=3, nminu=3)
    p = dict(dense.PAR, **my.PRODUCTION)
    assert (p["dtmax"], p["k"], p["nmin"], p["nminu"]) == (40.0, 8, 4, 6)    # A1: deep tiles keep the production windows
    assert set(my.WINDOWS) <= set(dense.PAR) and my.DEEP_ROWS == 100000


def test_tiles_boxes_and_lattice():
    assert my.tile_id(26, 0) == 26100 and my.tile_corner(26100) == (26, 0) and my.tile_name(26100) == "026+00"
    assert my.tile_name(my.tile_id(359, -7)) == "359-07"
    assert my.tile_box(26100) == [25.85, 27.15, -0.15, 1.15]                 # the survey's file box orph_25.85_27.15_-0.15_1.15
    assert my.tile_box(my.tile_id(0, -7)) == [-0.151, 1.151, -7.15, -5.85]
    assert my.centre(26100) == (26.5, 0.5) and my.centre(26101, 2) == (27.0, 2.0)
    assert my.box_tiles(26101, 2) == [26101, 26102, 27101, 27102]
    # the pilot's lattice (strip RA 0-45, Dec -7..5: corners from (0, -7), stride 2, offsets 0 and 1) seen from a sub-region
    pilot = lambda off: {a * 1000 + b + 100 for a in range(off, 45, 2) for b in range(-7 + off, 5, 2)}
    for off in (0, 1):
        sub = my.box_corners(26, 34, 0, 4, 2, off, origin=(0, -7))
        assert set(sub) == {t for t in pilot(off) if 26 <= t // 1000 < 34 and 0 <= t % 1000 - 100 < 4}
    assert my.box_corners(26, 30, 0, 4, 2, 0) == [26100, 26102, 28100, 28102]


def _ex():
    return dict(name=np.array(["e1", "e2"]), mjd=np.array([57000.1, 57001.1]), exptime=np.array([90.0, 90.0]),
                ra=np.array([26.5, 26.6]), dec=np.array([0.5, 0.4]), depth=np.array([23.4, np.nan]), filt=np.array(["r", "u"]),
                mid=np.array([57000.1 + 45 / 86400, 57001.1 + 45 / 86400]))


def _row(i, mjd, **kw):
    r = dict(id=f"1_{i}", ra="26.5", dec="0.5", mjd=repr(mjd), deltamjd="0", ndet="1", gmag="", rmag="22.4", imag="", zmag="",
             ymag="", vrmag="", class_star="0.9", fwhm="1.2", flags="0", gaia="", ls="")
    r.update(kw)
    return r


def test_loader_cuts_exposures_and_magerr():
    rows = [_row(0, 57000.1001), _row(1, 57000.1002, flags="2"), _row(2, 57000.1003, rmag="19.5"), _row(3, 57000.1004, fwhm="0.5"),
            _row(4, 57000.1005, gaia="123"), _row(5, 57000.1006, flags=""), _row(6, 57002.5),            # 6: no exposure
            _row(7, 57001.1002, rmag="99.99", gmag="21.0")]
    d = my.load_tile(rows, _ex())
    assert d["id"].tolist() == ["1_0", "1_7"] and d["nraw"][0] == 7                    # cuts; row 6 had no exposure
    assert d["expname"].tolist() == ["e1", "e2"] and d["expi"].tolist() == [0, 1]
    assert d["magerr"][0] == round(min(0.217 * 10 ** (0.4 * (22.4 - 23.4)), 0.5), 4)
    assert d["magerr"][1] == round(min(0.217 * 10 ** (0.4 * (21.0 - 23.0)), 0.5), 4)   # no depth: 23
    assert abs(d["V"][1] - (21.0 - 0.27)) < 1e-12 and d["night"].tolist() == [56999, 57000]
    raw = my.load_tile(rows, _ex(), cut=False)
    assert len(raw["id"]) == 7


def test_exposures_depth_and_fallbacks():
    d = dict(expname=np.array(["e1", "e2", "zz"]), expi=np.array([0, 2]), V=np.array([22.0, 22.5]), mjd=np.array([1.0, 2.0]),
             ra=np.array([3.0, 4.0]), dec=np.array([5.0, 6.0]), expbad=np.array([False, False, False]))
    e = my.exposures(d, _ex())
    assert e["depth"][0] == 23.4 + 0.17 and e["mid"][0] == _ex()["mid"][0]
    assert e["depth"][1] == e["depth"][2] == 23.4 + 0.17     # no depth, < 20 rows: the region's median; unknown exposure too
    assert (e["mid"][2], e["ra"][2], e["dec"][2]) == (2.0, 4.0, 6.0)
    d["expbad"][1] = True
    assert my.exposures(d, _ex())["depth"][1] == -99.0


def test_ctio_observer_is_the_survey_site():
    t = np.array([57000.1, 57400.3])
    off = np.linalg.norm(my.ctio(t) - orbit.observer(t, "W84")[1], axis=1) * 1.495978707e8
    assert (off < 30).all()                                 # km: the two site models agree to tens of km


def _bundle_units(b):
    for kind, ref in (("tiles", "real"), ("b20", "real_b20"), ("b21", "real_b21")):
        for f in sorted((b / "survey" / "seeds" / ref).glob("*.npz")):
            yield kind, int(f.stem), f


@pytest.mark.skipif(not BUNDLE, reason="ORBITSIFT_MULTIYEAR_FIXTURE not set (public fixture bundle, ~95 MB)")
def test_fixture_seed_tables_equal_the_survey(tmp_path):
    b = Path(BUNDLE)
    s = [my.run(b / "rows", b / "exposures.csv.gz", r, tmp_path, 2, origin=(0, -7), log=lambda *a: None) for r in REGIONS]
    assert sum(x["units"] for x in s) == 64 and not any(x["missing_tiles"] for x in s)
    units = list(_bundle_units(b))
    assert len(units) == 64
    for kind, t, f in units:
        a, r = my.load_seeds(tmp_path / kind / f"{my.tile_name(t)}.npz"), my.load_seeds(f)
        assert np.array_equal(a["off"], r["off"]) and np.array_equal(a["key"], r["key"]) and np.array_equal(a["nights"], r["nights"]), (kind, t)
        assert (np.abs(a["g"] - r["g"]) <= 1e-9 * np.abs(r["g"])).all() and (np.abs(a["gd"] - r["gd"]) <= 1e-9 * np.abs(r["g"])).all(), (kind, t)


@pytest.mark.skipif(not BUNDLE, reason="ORBITSIFT_MULTIYEAR_FIXTURE not set")
def test_fixture_keys_have_no_duplicates():
    b = Path(BUNDLE)
    ex = my.read_exposures(b / "exposures.csv.gz")
    seen = {}
    for f in sorted((b / "rows").glob("*.csv.gz")):
        d = my.load_tile(my.read_rows(f), ex, cut=False)
        k = my.key64(d)
        assert len(np.unique(k)) == len(k), f.name
        for i, v in zip(d["id"], k.tolist()):
            assert seen.setdefault(v, i) == i                # one key, one row id, across files
    with gzip.open(next((b / "rows").glob("*.csv.gz")), "rt") as f:
        assert next(csv.reader(f))[:3] == ["id", "ra", "dec"]
