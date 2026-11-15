"""dense: the anchor linker gives the links of the survey's own core, compiled and in Python; the row reductions; a tile
too dense to link is not_searched.

tests/fixtures/dense/tile.npz is a synthetic tile (1,159 rows on 14 exposures of 10 nights: noise, static sources, three
movers at 25-80 AU) already prepared by ``dense.prep``; dlcore.json holds what the survey's ``dlcore`` binary (source
md5 7fcd685a..., the one of its NSC DR2 production) returned on it for four parameter sets."""
import json
from pathlib import Path

import numpy as np
import pytest

from orbitsift import _native, cli, dense

FIX = Path(__file__).resolve().parent / "fixtures" / "dense"
NATIVE = hasattr(_native.lib, "dense_link")


def tile():
    z = np.load(FIX / "tile.npz")
    return {k: z[k] for k in z.files}


def same_links(got, ref):
    """Same members, order and counters; p, rms, nrms, vmed, tref equal within dense.RTOL (float rounding)."""
    assert [l["m"] for l in got] == [l["m"] for l in ref]
    for a, b in zip(got, ref):
        assert all(a[k] == b[k] for k in ("nights", "tn", "found", "expn", "intra_n", "intra_c"))
        for k in ("rms", "nrms", "vmed", "tref"):
            assert abs(a[k] - b[k]) <= dense.RTOL * max(abs(b[k]), 1e-3)
        assert np.allclose(a["p"], b["p"], rtol=dense.RTOL, atol=0)


@pytest.mark.parametrize("native", [False, pytest.param(True, marks=pytest.mark.skipif(not NATIVE, reason="orbitsift-native not built"))])
def test_links_equal_the_survey_core(native):
    P, ref = tile(), json.loads((FIX / "dlcore.json").read_text())
    for case, r in ref.items():
        links, st = dense.link(P, native=native, **r["par"])
        same_links(links, r["links"])
        assert [st[k] for k in dense.STATS[:11]] == [r["stat"][k] for k in dense.STATS[:11]] and st["unique"] == r["stat"]["uniq"], case
    assert ref["veto"]["stat"]["vetoed"] > 0 and ref["caps"]["stat"]["skipb"] > 0          # the cases reach those paths
    assert len(ref["default"]["links"]) == 3                                               # the three movers


def test_exposure_assignment():
    start, exptime = np.array([100.0, 100.002, 100.5]), np.array([90.0, 90.0, 30.0])
    mjd = np.array([100.0005, 100.0021, 100.50040, 100.5004 + 0.0019, 100.53, 99.0, 100.51])
    ndet = np.array([1, 1, 1, 1, 1, 1, 2])
    # inside; inside the next one; inside (slack); 0.0019 d after the end; too far; too early; merged row, 0.0097 d after
    assert dense.exposure_of(mjd, ndet, start, exptime).tolist() == [0, 1, 2, 2, -1, -1, 2]


def test_clump_mask_and_exposure_cap():
    rng = np.random.default_rng(0)
    n = 20000
    ra = np.r_[rng.uniform(10, 11, n), 10.5 + rng.normal(0, 0.003, 300)]
    dec = np.r_[rng.uniform(-1, 0, n), -0.5 + rng.normal(0, 0.003, 300)]
    expi = np.r_[np.zeros(n, int), np.ones(300, int)]
    bad, frac = dense.clump(expi, ra, dec, 2)
    assert bad[:n].sum() < 0.01 * n and bad[n:].sum() > 250 and frac < 0.01     # a uniform exposure keeps its rows
    ok, _ = dense.clump(expi, ra, dec, 2, factor=0)
    assert not ok.any()
    assert dense.expcap(expi, 3, 300).tolist() == [True, False, False] and not dense.expcap(expi, 3, 0).any()


def test_dense_tile_is_not_searched(tmp_path, monkeypatch, capsys):
    """More rows than dense.MAX_ROWS after the reductions: verdict not_searched (too_dense), never no_links."""
    import shutil
    shutil.copytree(Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures" / "cache", tmp_path / "c")
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path / "c"))
    monkeypatch.chdir(tmp_path)
    code = cli.main(["link", "--tile", "18.5", "-7.5", "--mode", "dense", "--json"])
    doc = json.loads(capsys.readouterr().out)
    r = doc["result"]
    assert code == 0 and r["verdict"] == "linked" and r["links"][0]["nights"] == 5              # 2014 QX441
    monkeypatch.setattr(dense, "MAX_ROWS", 1000)
    code = cli.main(["link", "--tile", "18.5", "-7.5", "--mode", "dense", "--json", "--force"])
    r = json.loads(capsys.readouterr().out)["result"]
    assert r["verdict"] == "not_searched" and r["not_searched"] == "too_dense" and r["n_links"] == 0
