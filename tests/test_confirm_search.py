"""confirm search mode (clouds of 1-60"): a source inside the cloud is a hit, the rotated and shifted clouds are clean, one
exposure alone gives no row."""
import numpy as np

from orbitsift import confirm as cf, extend
from test_extend import _synthetic


def test_search_hits_the_source_and_not_the_controls(tmp_path, monkeypatch):
    p, ra0, dec0 = _synthetic(tmp_path, monkeypatch, g_obj=21.0)
    monkeypatch.setattr(extend, "LS10", False)
    fr = extend.Frame(p, ra0, dec0)
    fr.time_src = "MJD-OBS+EXPTIME/2"
    monkeypatch.setattr(cf, "frames", lambda *a, **k: ([fr], "ok"))
    rng = np.random.default_rng(2)
    S = np.zeros((60, 6))
    off = rng.normal(0, 2.0, (60, 2))                                     # a cloud of ~2" around the source
    monkeypatch.setattr(cf.orbit, "predict", lambda S_, t0, mjd, site: (
        (ra0 + 1.0 / 3600 + off[:, :1] / 3600 / np.cos(np.radians(dec0))), (dec0 + off[:, 1:] / 3600)))
    x = dict(exposure="c4d_x", inst="DECam", site="W84", mid=57000.5, exptime=60.0, band="r", q99=5.0)
    r = cf.search(x, dict(t0=0.0), S, cf.RULE)
    assert r["status"] == "measured" and len(r["hits"]) == 1 and r["clean"]
    h = r["hits"][0]
    assert abs((h["ra"] - ra0) * np.cos(np.radians(dec0)) * 3600) < 0.1 and abs((h["dec"] - dec0) * 3600) < 0.1
    monkeypatch.setattr(cf, "predict", lambda st, mjd, site: (ra0, dec0))
    assert cf.search_rows([r], {}, cf.RULE) == []                         # one exposure of the night alone: no row
    r2 = dict(r, exposure="c4d_y", hits=[dict(h, mid=h["mid"] + 0.01)])
    assert len(cf.search_rows([r, r2], {}, cf.RULE)) == 2                 # two exposures of one night agree
