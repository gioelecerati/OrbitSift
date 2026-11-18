"""growth: the frozen preset A2 (values and its sha256), the shift controls, the duplicate rule, P_chance, the seed-table
order; with the native kernels, a synthetic object over three seasons among random rows is grown from a 3-night seed to
all its nights; with the public fixture bundle (ORBITSIFT_MULTIYEAR_FIXTURE) and a DE440s kernel (ORBITSIFT_DE440S), the
growth of the fixture's own seed tables gives the candidates of the survey's code on the same input, to the last bit
(the shift controls and the recall on the fixture: benchmarks/validate.py --multiyear)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from orbitsift import growth, multiyear, orbit
from orbitsift._native import lib

NATIVE = lib is not None and hasattr(lib, "grow")
_FX = Path(__file__).parents[1] / "benchmarks" / "fixtures" / "multiyear"      # fixtures_bundle.py unpack of the multi-year bundle
BUNDLE = os.environ.get("ORBITSIFT_MULTIYEAR_FIXTURE") or (str(_FX) if (_FX / "MANIFEST.json").exists() else None)
KERNEL = os.environ.get("ORBITSIFT_DE440S")


def test_preset_a2_is_the_frozen_line():
    p = growth.preset("a2")
    g, f = p["rule"]["growth"], p["rule"]["final"]
    line = dict(kv.split("=") for kv in p["growth_line"].split())
    for k in ("rcap", "minfar", "maxmem", "maxc", "rcapmin"):
        assert g[k] == float(line[k])
    assert (f["fchi"], f["pfa"], f["rawgate"]) == (2.0, 0.02, 1) and line["sets"] == "b20,b21"
    assert {k: v for k, v in g.items() if k not in line} == {k: v for k, v in growth.PAR.items() if k not in line and k != "nthreads"}
    assert p["rule"]["seeds"]["windows"] == multiyear.WINDOWS and p["rule"]["seeds"]["deep_rows"] == multiyear.DEEP_ROWS
    assert p["rule_sha256"] == "76b33068039b4db7176c7223edde190d7dd6a33bdcd1b5076625a51b6537653f"


def test_preset_edit_is_refused(tmp_path, monkeypatch):
    p = growth.preset("a2")
    p["rule"]["growth"]["maxc"] = 4000
    (tmp_path / "a2.json").write_text(json.dumps(p))
    monkeypatch.setattr(growth, "PRESETS", tmp_path)
    with pytest.raises(ValueError, match="sha256"):
        growth.preset("a2")
    with pytest.raises(ValueError, match="unknown preset"):
        growth.preset("a9")


def test_shift_is_rigid_per_night_and_repeatable():
    rng = np.random.default_rng(1)
    c = dict(ra=rng.uniform(10, 11, 400), dec=rng.uniform(-5, -4, 400), night=np.repeat(np.arange(56900, 56908), 50))
    a, b = growth.shift(c, 2), growth.shift(dict(c, ra=c["ra"][::-1], dec=c["dec"][::-1], night=c["night"][::-1]), 2)
    da, dd = (a["ra"] - c["ra"]) * np.cos(np.radians(c["dec"])) * 3600, (a["dec"] - c["dec"]) * 3600
    for n in np.unique(c["night"]):
        m = c["night"] == n
        assert np.ptp(dd[m]) < 1e-6 and 20 <= abs(dd[m][0]) <= 60 and 20 <= abs(da[m][0]) * 1.0001 and abs(da[m][0]) <= 60.01
    assert np.array_equal(b["ra"][::-1], a["ra"]) and not np.array_equal(growth.shift(c, 3)["ra"], a["ra"])
    assert growth.control_seed("shift3") == 3 and growth.control_seed(None) is None
    with pytest.raises(ValueError):
        growth.control_seed("rotate1")


def test_dedup_and_pchance():
    c = lambda rows, n, chi: dict(rows=rows, nights=n, chi2nu=chi)
    keep = growth.dedup([c([1, 2, 3, 4], 7, 1.0), c([1, 2, 5, 6, 7], 8, 1.5), c([3, 9, 10], 7, 0.5), c([11, 12], 7, 0.1)])
    assert [k["rows"] for k in keep] == [[1, 2, 5, 6, 7], [11, 12], [3, 9, 10]]
    assert growth.pchance(dict(nights=6, fpr=0.3), 6) == 1.0
    assert abs(growth.pchance(dict(nights=8, fpr=0.3), 6) - (1 - np.exp(-0.3) * 1.3)) < 1e-15


def test_seed_tables_in_the_survey_order(tmp_path):
    for sub, names in (("tiles", ["017-01", "003-06", "021+02"]), ("b21", ["018-03"]), ("b20", ["020-04"])):
        (tmp_path / sub).mkdir()
        for n in names:
            multiyear.save_seeds(dict(off=np.zeros(1, np.int64), key=np.zeros(0, np.uint64), g=np.zeros(0), gd=np.zeros(0),
                                      nights=np.zeros(0), stat={}), tmp_path / sub / f"{n}.npz")
    # str(tile id): 17099 < 21102 < 3094 (the survey's sorted file names)
    assert [n for n, _ in multiyear.seed_tables(tmp_path)] == ["tiles/017-01", "tiles/021+02", "tiles/003-06", "b20/020-04", "b21/018-03"]


def _synthetic():
    """Earth on a circle (equatorial axes), an object at 40 au seen on 11 nights in three seasons, 300 random rows per night;
    the seed: its nights 0, 10 and 30 d."""
    gm = growth.fsum(growth.GM)
    t = np.arange(56500.0, 57800.0, 0.125)
    w, eps = 2 * np.pi / 365.25, np.radians(23.44)
    R = np.array([[1, 0, 0], [0, np.cos(eps), -np.sin(eps)], [0, np.sin(eps), np.cos(eps)]])
    P = (R @ np.array([np.cos(w * (t - 56500)), np.sin(w * (t - 56500)), 0 * t])).T
    V = (R @ np.array([-w * np.sin(w * (t - 56500)), w * np.cos(w * (t - 56500)), 0 * t])).T
    earth = dict(t=t, P=P, V=V, GM=gm)
    lat, re = np.radians(-30.1652), 6378.137 / 1.495978707e8 * 0.9984
    tobs = 56900.1 + np.array([0, 1, 3, 10, 30, 365, 367, 385, 730, 735, 745], float)    # UTC, one exposure per night
    tdb = tobs + growth.TDB
    j = ((tdb - t[0]) // 0.125).astype(int)
    s = ((tdb - t[j]) / 0.125)[:, None]
    geo = (2 * s**3 - 3 * s**2 + 1) * P[j] + (s**3 - 2 * s**2 + s) * V[j] * 0.125 + (-2 * s**3 + 3 * s**2) * P[j + 1] + (s**3 - s**2) * V[j + 1] * 0.125
    lst = np.radians((280.46061837 + 360.98564736629 * (tobs - 51544.5)) % 360 - 70.8150)
    obs = geo + re * np.stack([np.cos(lat) * np.cos(lst), np.cos(lat) * np.sin(lst), np.full_like(lst, np.sin(lat))], -1)
    u = geo[0] / np.linalg.norm(geo[0])
    x0 = 40.0 * u
    v0 = np.sqrt(gm / 40.0) * np.cross([0.05, -0.1, 1.0], u) / np.linalg.norm(np.cross([0.05, -0.1, 1.0], u))
    ra, dec = orbit.radec(x0, v0, tdb[0] + 2400000.5, tdb + 2400000.5, obs, gm=gm)
    rng = np.random.default_rng(7)
    noise = 0.1 / 3600
    rows = [dict(ra=ra[0][k] + rng.normal(0, noise) / np.cos(np.radians(dec[0][k])), dec=dec[0][k] + rng.normal(0, noise), mjd=tobs[k]) for k in range(len(tobs))]
    for k in range(len(tobs)):
        for _ in range(300):
            rows.append(dict(ra=ra[0][k] + rng.uniform(-1, 1), dec=dec[0][k] + rng.uniform(-1, 1), mjd=tobs[k] + rng.uniform(0, 1e-3)))
    cat = {f: np.array([r[f] for r in rows]) for f in ("ra", "dec", "mjd")}
    n = len(rows)
    cat.update(key=np.arange(n, dtype=np.uint64) + 1000, V=np.full(n, 22.0, "f4"), sig=np.full(n, 0.1, "f4"), lvl=np.zeros(n, np.int32),
               night=np.floor(cat["mjd"] - 0.5).astype(np.int32))
    cat["exp"] = cat["night"] - cat["night"].min()
    seed = dict(key=cat["key"][[0, 3, 4]], off=np.array([0, 3]), g=np.array([1 / 40.0]), gd=np.array([0.0]))
    return cat, [seed], earth


@pytest.mark.skipif(not NATIVE, reason="needs orbitsift-native with grow (pip install ./native)")
def test_synthetic_object_is_grown_over_three_seasons():
    cat, seeds, earth = _synthetic()
    p = growth.preset("a2")["rule"]
    par = dict(p["growth"], **{k: p["final"][k] for k in growth.FINAL})
    r = growth.grow(cat, seeds, earth, par, threads=2)
    assert len(r["cands"]) == 1, r["stat"]
    c = r["cands"][0]
    assert sorted(c["ids"]) == list(range(1000, 1011)) and c["nights"] == 11 and c["chi2nu"] < 2 and c["pch"] < 1e-6
    assert abs(1 / c["gamma"] - 40.0) < 0.5
    assert growth.grow(cat, seeds, earth, par, threads=1)["cands"] == r["cands"]          # threads change nothing
    assert growth.grow(cat, seeds, earth, par, control="shift1", threads=2)["cands"] == []  # the shifted nights do not link


FIX = Path(BUNDLE or ".")
# the survey's own growth code (deslink growlib.py + grow, portable build) on the fixture's seed tables and catalogue:
# (sorted row keys -> nights, chi2/nu, P_chance); block 4 report, identical to the last bit
SURVEY_FIXTURE = FIX / "survey" / "growth_fixture.json"


@pytest.mark.skipif(not (NATIVE and BUNDLE and KERNEL), reason="needs the native kernels, ORBITSIFT_MULTIYEAR_FIXTURE and ORBITSIFT_DE440S")
def test_fixture_growth_equals_the_survey_code(tmp_path):
    cats = []
    for k, reg in enumerate([(3, 10, -6, -4), (17, 22, -4, 3)]):
        multiyear.run(FIX / "rows", FIX / "exposures.csv.gz", reg, tmp_path / f"r{k}", boxes=0, cat=True, log=lambda *a: None)
        cats.append(dict(np.load(tmp_path / f"r{k}" / "catalogue.npz")))
    cat = multiyear.join_catalogues(cats)
    sv = tmp_path / "sv"
    for s, d in (("tiles", "real"), ("b20", "real_b20"), ("b21", "real_b21")):
        (sv / s).mkdir(parents=True)
        for f in (FIX / "survey" / "seeds" / d).glob("*.npz"):
            (sv / s / f.name).symlink_to(f)
    p = growth.preset("a2")["rule"]
    par = dict(p["growth"], **{k: p["final"][k] for k in growth.FINAL})
    r = growth.grow(cat, [t for _, t in multiyear.seed_tables(sv)], growth.earth_table(KERNEL), par, threads=4)
    ref = json.loads(SURVEY_FIXTURE.read_text())
    got = {" ".join(map(str, sorted(c["ids"]))): [c["nights"], c["chi2nu"], c["pch"], c["q"]] for c in r["cands"]}
    assert got == ref["real"]["cands"] and r["stat"]["finals"] == ref["real"]["finals"]
