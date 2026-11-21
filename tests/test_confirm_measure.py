"""confirm: forced photometry on a synthetic frame (the helper of test_extend) at the prediction, the local and null tracks
and a twin."""
import numpy as np

from orbitsift import confirm as cf, extend
from test_extend import _synthetic


def test_measure_frame_source_twin_and_tracks(tmp_path, monkeypatch):
    p, ra0, dec0 = _synthetic(tmp_path, monkeypatch, g_obj=21.5)
    monkeypatch.setattr(extend, "LS10", False)
    fr = extend.Frame(p, ra0, dec0)
    fr.time_src = "MJD-OBS+EXPTIME/2"
    monkeypatch.setattr(cf, "predict", lambda st, mjd, site: (ra0, dec0))
    x = dict(exposure="c4d_x", mid=57000.5, pa=30.0)
    (r, z), (t, zt) = cf.measure_frame(fr, x, {}, cf.RULE, shifts=((0.0, 0.0), (30.0, 0.0)))
    assert r["status"] == "measured" and len(r["f"]) == 33 and z.shape == (51, 51)
    f, e = r["f"][0]
    assert abs(f / 10 ** (-0.4 * (21.5 - 23)) - 1) < 0.1 and f / e > 20             # G = 21.5 in units of G = 23
    assert r["fit"]["offset"] < 0.2 and r["fit"]["masked"] is False
    assert r["frame_mid"] == 57000.5 and r["dt_s"] == 0.0 and r["time_src"] == "MJD-OBS+EXPTIME/2"
    assert np.median([abs(v[0] / v[1]) for v in r["f"][9:] if v]) < 2              # null tracks: noise (a few hit stars)
    assert abs(t["f"][0][0] / t["f"][0][1]) < 5                                     # the twin 30" away: noise
    feats = cf.features({"c4d_x": dict(r, plan=dict(exp="c4d_x", night=1, mid=57000.5))}, {"c4d_x": z})
    assert feats["off"] < 0.2 and feats["nights"] == 1 and not cf.stack_rule(feats)["passed"]       # one night only


def test_tracks_and_twins_are_fixed():
    T = cf.tracks(10.0, 0.0, 90.0)                       # motion due east: 'along' = +RA
    assert len(T) == 33 and abs((T[1][0] - 10.0) * 3600 - 4.0) < 1e-6 and abs(T[5][1] * 3600 - (-4.0)) < 1e-6
    tw = cf.twin_offsets(4)
    assert tw == cf.twin_offsets(4) and all(20 <= np.hypot(*o) <= 50 for o in tw)
    import hashlib
    assert hashlib.sha1(np.round(extend.CONTROLS[:24], 9).tobytes()).hexdigest()[:12] == CONTROLS_SHA


CONTROLS_SHA = "0889552ddac8"     # the seeded draw at import: every hand run used these 24 places
