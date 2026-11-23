"""Crashes found on false links and in vetting (23 Nov 2026): each case must give a verdict, not an exception."""
import numpy as np

from orbitsift import confirm as cf, images, net, orbit

R = cf.load_rule(None, "confirm_v2")[0]


def test_orbit_fit_two_rows_is_none():
    arc = orbit.Arc([57170.1, 57171.1], [150.0, 149.98], [-10.0, -9.993], 0.1, "W84")
    assert orbit.fit(arc) is None


def test_night_motion_two_other_rows_untestable():
    rows = [dict(i=0, ok=True, mid=57170.10, ra=150.000, dec=-10.0, sig=0.05, site="W84"),
            dict(i=1, ok=True, mid=57170.14, ra=149.999, dec=-10.0, sig=0.05, site="W84"),
            dict(i=2, ok=True, mid=57171.10, ra=149.980, dec=-9.993, sig=0.05, site="W84"),
            dict(i=3, ok=True, mid=57172.10, ra=149.960, dec=-9.986, sig=0.05, site="W84")]
    assert cf.night_motion(rows, R) == []


def test_own_exposure_prefers_the_pointing_that_holds_the_row():
    t = 57000.5                                                            # synthetic: two pointings 1.5 deg apart
    T = dict(inst=np.array(["DECam", "DECam"]), mjd_mid=np.array([t + 20 / 86400, t - 50 / 86400]),
             ra=np.array([201.5, 200.0]), dec=np.array([5.0, 5.0]))
    assert cf.own_exposure(T, t, R) == 0                                   # nearest in time without a position
    assert cf.own_exposure(T, t, R, 200.05, 5.1) == 1                      # the one whose chips hold the row
    assert cf.own_exposure(T, t + 1, R, 200.05, 5.1) is None


def test_truncated_cached_ccd_is_fetched_again(tmp_path, monkeypatch):
    good = b"SIMPLE  =                    T" + b" " * (2880 - 30)
    rec = dict(md5sum="ab" * 16, hdu_idx=3)
    p = tmp_path / f"{rec['md5sum']}_4.fits"
    p.write_bytes(good[:1000])                                   # an interrupted copy
    monkeypatch.setattr(images, "CCD_CACHE", str(tmp_path))
    monkeypatch.setattr(net, "fetch", lambda *a, **k: good)
    assert images.retrieve(rec, tmp_path).read_bytes() == good
    assert (tmp_path / (p.name + ".bad")).exists()


def test_three_row_joint_fit_is_flagged_zero_rms():
    """3 rows give 6 residuals for 6 unknowns: an exact fit (rms ~1e-10") must not pass the bar's fit item (INDEP_REG: rms > 0)."""
    rows = [dict(ra=150.0, dec=-10.0, mid=57170.1, sig=0.1, site="W84"), dict(ra=149.99, dec=-9.997, mid=57171.1, sig=0.1, site="W84"),
            dict(ra=149.98, dec=-9.994, mid=57172.1, sig=0.1, site="W84")]
    J = cf.joint(rows, R)
    assert not J.get("ok") or J["rms_zero"]
