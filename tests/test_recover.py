"""Seeded recovery (orbitsift.recover, `orbitsift recover`): the frozen rule, published-row handling, the site parallax, the
decision rule, and with the native kernels + ORBITSIFT_DE440S the survey's own self-check; with ORBITSIFT_RECOVER_FIXTURE too
the worked case 2016 SS57 (a folder: ss57_band.npz = NSC rows within 0.3 deg of its 2012-2019 track, ss57_expected.json = the
survey's results; not in the repository, see docs/guide-recover.md). tests/fixtures/recover holds its public MPC rows."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from orbitsift import growth, recover

FIX = Path(__file__).resolve().parent / "fixtures" / "recover"
KERNEL = os.environ.get("ORBITSIFT_DE440S")
BAND = Path(os.environ.get("ORBITSIFT_RECOVER_FIXTURE", "/nonexistent"))


def _native():
    from orbitsift._native import lib
    return lib is not None and hasattr(lib, "grow")


needs_kernel = pytest.mark.skipif(not (_native() and KERNEL and Path(KERNEL).exists()), reason="needs the native grow kernel and ORBITSIFT_DE440S")
needs_band = pytest.mark.skipif(not (BAND / "ss57_band.npz").exists(), reason="needs ORBITSIFT_RECOVER_FIXTURE (the 2016 SS57 band)")


def test_preset_is_the_frozen_rule():
    p = recover.preset()
    g, d = p["rule"]["growth"], p["rule"]["decision"]
    assert p["rule_sha256"] == growth.rule_sha(p["rule"])
    # lr.py's PAR with the h1 line (rcap=648000 rcapmin=4500 maxc=50000 dmag=1.5)
    assert (g["gmin"], g["gmax"], g["rcap"], g["rcapmin"], g["maxc"], g["dmag"], g["minfar"], g["nfinal"], g["arccut"], g["cell"], g["maxmem"]) == \
        (0.01, 0.05, 648000.0, 4500.0, 50000, 1.5, 2, 1, 0.0, 0.05, 2)
    assert set(g) == set(growth.PAR) - {"nthreads"}
    assert (d["nmin"], d["dchi"], d["pmax"], d["hint_nmin"]) == (4, 3.0, 0.05, 3)


def test_published_rows():
    r = lambda **k: dict(dict(Obstype="optical", obstime="2016-09-20T12:00:00.000Z", ra="35.5", dec="0.5", stn="568", mag="23.5", band="r"), **k)
    rows = [r(), r(),                                               # an exact repeat: once
            r(obstime="2003-01-01T00:00:00Z", band="R", rmsra="0.6", rmsdec="0.2"),
            r(obstime="2007-01-01T00:00:00Z", mag=""), r(mode="RAD"), r(deprecated="x"), r(stn="C51"), r(Obstype="satellite")]
    o = recover.published(rows)
    assert len(o["mjd"]) == 3 and list(o["mjd"]) == sorted(o["mjd"])
    assert list(o["sig"]) == [0.6, 0.35, 0.2]                     # rms if larger; era floors 0.45 / 0.35 / 0.20
    assert o["V"][0] == pytest.approx(23.9) and np.isnan(o["V"][1]) and o["V"][2] == pytest.approx(23.64)
    assert o["mjd"][2] == 57651.5
    assert len(recover.published([{"ADES_DF": rows}])["mjd"]) == 3   # the survey's get-obs files


def test_site_parallax():
    """prep.py check: a point 40 au away seen from Maunakea; to_ctio gives the direction from the kernel's CTIO."""
    t = np.array([52950.3, 57000.6])
    p = 40.0 * recover._unit(np.array([10.0, 200.0]), np.array([-5.0, 12.0]))
    g1 = p - np.array([recover._geo(*recover._site("568"), u) for u in t])
    g2 = p - recover._ctio(t)
    rd = lambda g: (np.degrees(np.arctan2(g[:, 1], g[:, 0])) % 360, np.degrees(np.arcsin(g[:, 2] / np.linalg.norm(g, axis=1))))
    a, b = recover.to_ctio(*rd(g1), t, ["568", "568"], np.linalg.norm(g1, axis=1))
    a2, b2 = rd(g2)
    a1, b1 = rd(g1)
    err = np.hypot((a - a2) * np.cos(np.radians(b2)), b - b2).max() * 3600
    shift = np.hypot((a1 - a2) * np.cos(np.radians(b2)), b1 - b2).max() * 3600
    assert err < 1e-4 and 0.05 < shift < 0.5


def test_decision_rule():
    s = lambda seed, n, dchi, fpr, ids: dict(seed=seed, n=n, nrow=n, dchi=dchi, fpr=fpr, chi2nu=0.5, seas=2, span=900.0, gamma=1 / 30,
                                             ids=ids, det=[], q=[0] * 6, tref=0.0)
    meta = lambda k: dict(key=f"o{k}", t0=0.0, t1=1.0, arc=1.0, nights=2, V=23.0)
    res = dict(seeds=[meta(k) for k in range(5)], sets=[
        s(0, 5, 1.0, 1e-3, [1, 2]), s(0, 4, 0.5, 1e-3, [1, 3]), s(0, 3, 0.1, 1e-3, [9]),   # 0: proposal (most nights), not ambiguous
        s(1, 4, 3.5, 1e-3, [4]), s(1, 3, 1.0, 1e-3, [5]),                                    # 1: dchi too large at n=4 -> hint
        s(2, 4, 1.0, 1e-3, [6]), s(2, 4, 2.0, 1e-3, [7]),                                    # 2: two passing sets sharing no row -> ambiguous
        s(3, 4, 1.0, 0.5, [8])])                                                              # 3: P* too large; 4: no set
    d = {x["key"]: x for x in recover.decide(res)}
    assert set(d) == {"o0", "o1", "o2"}
    assert d["o0"]["kind"] == "proposal" and d["o0"]["n"] == 5 and d["o0"]["T"] == 3 and not d["o0"]["rival"]
    assert d["o1"]["kind"] == "hint" and d["o1"]["n"] == 3
    assert d["o2"]["kind"] == "ambiguous"
    assert d["o0"]["pstar"] == pytest.approx(1 - np.exp(-3 * recover._tail(1e-3, 3)))
    assert recover.pstar(dict(n=4, fpr=0.5), 1) > 0.05


@needs_kernel
def test_survey_selftest():
    """lr.py self on the Mac (survey code, portable and Apple-libm builds): 216 / 226 sets, fit4 7937 / 7984."""
    rs = recover.selftest(growth.earth_table(KERNEL, *recover.EARTH_SPAN))
    assert [(r["sets"], r["largest_ours"], r["largest_true"], r["max_nights"], r["fit4"], r["ok"]) for r in rs] == \
        [(216, 5, 5, 5, 7937, True), (226, 3, 0, 3, 7984, True)]


@needs_kernel
@needs_band
def test_ss57_against_the_survey():
    """The survey's seed on the band: every set equal to the survey's code (portable build) to the last bit; the frozen strip
    run's rows, det, dchi and chi2/nu exactly, 1/gamma to 1e-13; fpr (and so P*) differs: it depends on the kernel's grid origin
    and night mean times, i.e. on the whole catalogue (docs/guide-recover.md). Controls: no set."""
    e = growth.earth_table(KERNEL, *recover.EARTH_SPAN)
    x = json.loads((BAND / "ss57_expected.json").read_text())
    cat = dict(np.load(BAND / "ss57_band.npz"))
    res = recover.search(cat, [x["seed"]], e)
    key = lambda s: (s["n"], s["chi2"])
    for a, b in zip(sorted(res["sets"], key=key), sorted(x["survey_band_sets"], key=key), strict=True):
        assert all(a[f] == b[f] for f in ("n", "nrow", "chi2", "chi0", "dchi", "chi2nu", "fpr", "rms", "gamma", "ids", "det", "q", "tref", "z"))
    (d,) = recover.decide(res)
    st = x["strip_props"]
    assert d["kind"] == "proposal" and d["ids"] == st["ids"] and d["det"] == st["det"] and (d["n"], d["T"]) == (st["n"], st["T"])
    assert d["dchi"] == st["dchi"] and d["chi2nu"] == st["chi2nu"] and abs(d["r_au"] / st["r_au"] - 1) < 1e-13
    for m in ("shift1", "shift2", "shift3"):
        assert recover.search(cat, [x["seed"]], e, control=m)["sets"] == []


@needs_kernel
@needs_band
def test_ss57_cli(tmp_path, monkeypatch):
    """The command with its own seed (published rows from a local file, distances from the library's fit)."""
    import shutil

    from orbitsift import cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "cache"))
    (tmp_path / "cache").mkdir()
    shutil.copy(FIX / "ObsCodes.html", tmp_path / "cache")          # the two sites of its rows (568, T09): no download
    args = ["recover", "2016 SS57", "--astrometry", str(FIX / "2016_SS57_getobs.json"), "--catalogue", str(BAND / "ss57_band.npz"),
            "--kernel", KERNEL]
    assert cli.main([*args, "-o", "r.json"]) == 0
    r = json.loads((tmp_path / "r.json").read_text())
    st = json.loads((BAND / "ss57_expected.json").read_text())["strip_props"]
    (d,) = r["decision"]
    assert r["verdict"] == "recovered" and d["ids"] == st["ids"] and d["n"] == 4 and abs(d["dchi"] - st["dchi"]) < 1e-3
    assert r["orbit"]["after"]["sigma_a"] < r["orbit"]["before"]["sigma_a"] / 10
    assert cli.main([*args, "--control", "shift1", "-o", "c.json"]) == 1
    assert json.loads((tmp_path / "c.json").read_text())["verdict"] == "not_recovered"
