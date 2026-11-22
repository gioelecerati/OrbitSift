"""confirm: the three per-row tests (profile vs the CCD's stars, same-night motion, brightness) and that confirm_v1
keeps the rows they would remove."""
import numpy as np

from orbitsift import confirm as cf, orbit

V1 = cf.load_rule(name="confirm_v1")[0]


def _img(s_obj):
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:200, :200]
    r = rng.normal(0, 1.0, (200, 200))
    stars = [(x, y) for x in (30, 70, 130, 170) for y in (30, 170)]
    for x, y, s in [(x, y, 1.6) for x, y in stars] + [(100, 100, s_obj)]:
        r +=2000 / (2 * np.pi * s * s) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    return r, np.zeros_like(r, bool), np.array(stars, float)


def test_profile_flags_a_row_sharper_than_the_stars():
    r, bad, st = _img(0.8)                                   # a cosmic-ray-like row: half the stars' width
    p = cf.profile(r, bad, (100.0, 100.0), st)
    assert p["n_stars"] == 8 and p["conc_minus_star"] > 0.2
    assert cf.sharp(dict(shape=0.5), p) is True
    assert cf.sharp(dict(shape=0.9), p) is False             # both conditions are needed
    r, bad, st = _img(1.6)                                   # a point source like the stars
    p = cf.profile(r, bad, (100.0, 100.0), st)
    assert abs(p["conc_minus_star"]) < 0.02 and cf.sharp(dict(shape=1.0), p) is False
    assert cf.sharp(dict(shape=0.5), dict(p, n_stars=4)) is None          # too few stars: untested


def _rows(shift_night=None, mag_off=None):
    """A 40 au object seen on 3 nights (2 rows 1 h apart each) by its own orbit; a row of one night can be moved."""
    st = dict(state=orbit.state_from_elements(40.0, 0.05, 5.0, 80.0, 30.0, 10.0, 2459000.5), t0=2459000.5)
    out = []
    for n, t in enumerate((59000.1, 59030.1, 59060.1)):
        for k, dt in enumerate((0.0, 1 / 24)):
            ra, de = cf.predict(st, t + dt, "W84")
            if shift_night == n and k == 1:
                de += 1.5 / 3600                             # wrong motion within the night (a different source)
            m = 22.0 + (2.0 if mag_off == (n, k) else 0.0)
            out.append(dict(ok=True, ra=ra, dec=de, mid=t + dt, sig=0.08, site="W84", band="r", mag=m))
    return out


def test_motion_brightness_and_the_combined_step():
    """Night 1 moves wrongly within the night, row 0 is 2 mag off, row 4 is sharp: each test removes its rows only."""
    rows = _rows(mag_off=(0, 0))
    B = cf.brightness([dict(r, i=k) for k, r in enumerate(rows)])
    assert B[0]["failed"] and abs(B[0]["d_band"] - 2.0) < 1e-9 and not any(B[k]["failed"] for k in B if k != 0)
    rows = _rows(shift_night=1, mag_off=(0, 0))
    rows[4]["sharp"] = True
    ci, cn = rows[:4], rows[4:]
    rt = cf.row_tests(ci, cn)
    bad = [k for k, r in enumerate(ci + cn) if not r["ok"]]
    assert bad == [0, 2, 3, 4] and rows[4]["row_test"] == ["sharper than the PSF"] and rows[0]["row_test"] == ["brightness"]
    assert [x["failed"] for x in rt["motion"]] == [False, True, False]
    rows = _rows(shift_night=1, mag_off=(0, 0))
    assert cf.row_tests(rows[:4], rows[4:], V1) == {} and all(r["ok"] for r in rows)


def test_presets_differ_only_by_the_row_tests():
    r2, p2, mod = cf.load_rule()
    assert not mod and p2["name"] == "CONFIRM_V2"
    assert {k: v for k, v in r2.items() if not k.startswith(("row_sharp", "row_motion", "row_mag"))} == V1
