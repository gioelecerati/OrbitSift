"""Plugin satellites (plugins/satellites): a synthetic irregular moon of Saturn fitted back from its rows.

Planets on circular orbits stand in for DE440s, so the test is offline and needs no kernel; the rows are made with
the plugin's own model and 0.1" noise."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rebound")
sys.path.append(str(Path(__file__).resolve().parent.parent / "plugins" / "satellites"))   # also when not installed
S = pytest.importorskip("orbitsift_satellites")

A = {1: 0.387, 2: 0.723, 3: 1.0, 4: 1.524, 5: 5.203, 6: 9.537, 7: 19.19, 8: 30.07}
GM = {b: (S.GM[b] if b in (6, 10) else 0.0) for b in S.GM}       # the Sun and Saturn only: an exact two-body ephemeris


def fake_eph(body, jd):
    """The Sun and Saturn on circular orbits about their barycentre; the other planets massless on circular orbits."""
    mu = GM[10] + GM[6]
    a = A[6 if body == 10 else body]
    n = math.sqrt((mu if body in (6, 10) else GM[10]) / a ** 3)
    th = n * (jd - 2451545.0) + (6 if body == 10 else body)
    f = -GM[6] / mu if body == 10 else GM[10] / mu if body == 6 else 1.0
    return f * a * np.array([math.cos(th), math.sin(th), 0.0]), f * a * n * np.array([-math.sin(th), math.cos(th), 0.0])


def test_satfit_recovers_a_synthetic_moon_of_saturn(monkeypatch):
    monkeypatch.setattr(S, "GM", GM)
    jd0 = 2460000.5
    P, Pv = fake_eph(6, jd0)
    r, e, i = 0.10, 0.0, math.radians(150.0)                       # a retrograde moon at 0.1 AU, ~0.23 Hill radii
    v = math.sqrt(S.GM[6] / r)
    x = np.r_[P + r * np.array([1.0, 0, 0]), Pv + v * np.array([0, math.cos(i), math.sin(i)])]
    mjd = [m + y + n for y in (0, 365, 700) for n in (0, 3, 30) for m in (59950, 59950.05)]   # 3 nights a season
    rows = [dict(mjd=m, ra=0.0, dec=0.0, stn="807") for m in mjd]
    ra, de = S.radec(S.directions(fake_eph, x[None], jd0, S.Obs(rows, fake_eph, 6)))
    rng = np.random.default_rng(1)
    for k, row in enumerate(rows):
        row["ra"] = ra[0, k] + rng.normal(0, 0.1) / 3600 / math.cos(math.radians(de[0, k]))
        row["dec"] = de[0, k] + rng.normal(0, 0.1) / 3600
    res = S.fit(rows, "saturn", fake_eph, nstart=3, log=lambda *a: None)
    assert res["verdict"] == "bound_fit" and res["rms"] < 0.2
    el = res["elements"]
    true = S.planetocentric(fake_eph, 6, x, jd0)                    # ecliptic elements of the synthetic state
    assert el["center"] == "saturn" and abs(el["a"] / true["a"] - 1) < 0.02 and abs(el["i"] - true["i"]) < 1 and el["i"] > 90
    assert res["binding"]["hill_frac_max"] < 0.5 and res["binding"]["energy_max"] < 0
    eph = S.ephemeris(fake_eph, "saturn", res["state"], res["jd0"], res["cov"], [mjd[0]], "807", nclones=50)
    assert math.hypot((eph[0]["ra"] - ra[0, 0]) * math.cos(math.radians(de[0, 0])), eph[0]["dec"] - de[0, 0]) * 3600 < 0.3


def test_rows_parse_mpc_80_columns(tmp_path):
    ln = f"{'':5}{'K24A00A':7}  C{'2024 01 02.50000 '}{'01 02 03.000'}{'-04 05 06.00'}{'':9}{'22.0 V'}{'':6}807"
    assert len(ln) == 80
    f = tmp_path / "o.mpc"
    f.write_text(ln + "\n" + ln[:14] + "s" + ln[15:] + "\n")        # the second (satellite) line is skipped
    (r,) = S.read_rows(f)
    assert r["stn"] == "807" and abs(r["mjd"] - 60311.5) < 1e-9
    assert abs(r["ra"] - 15.5125) < 1e-9 and abs(r["dec"] + 4.085) < 1e-9


def test_satmoons_needs_every_checked_row(monkeypatch):
    """A moon near the object in one season only is a coincidence (near_some), near at every checked row an
    identification to look at (within); Horizons is stubbed: it would receive times and sites only."""
    rows = [dict(mjd=60000.0 + d, ra=100.0, dec=20.0, stn="807") for d in (0, 1, 400, 401)]
    monkeypatch.setattr(S, "moon_ids", lambda body: [601, 602])
    pos = {601: lambda m: (100.0 + 30 / 3600, 20.0), 602: lambda m: (100.0 + (30 if m < 60200 else 3000) / 3600, 20.0)}
    monkeypatch.setattr(S, "horizons_radec", lambda naif, site, mjds: (f"moon {naif}", [pos[naif](m) for m in mjds]))
    r = S.near_moons(rows, "saturn", radius=60, log=lambda *a: None)
    assert len(r["checked_rows"]) == 2
    assert [m["id"] for m in r["within"]] == [601] and {m["id"] for m in r["near_some"]} == {601, 602}


def test_ephemeris_one_site_per_time_in_one_propagation(monkeypatch):
    """Several sites in one call (one propagation of the clones) give the same positions and sigmas as one call per
    site (to 1e-5", IAS15 stops at other times); one site as a string is unchanged."""
    monkeypatch.setattr(S, "GM", GM)
    jd0 = 2460000.5
    P, Pv = fake_eph(6, jd0)
    v = math.sqrt(S.GM[6] / 0.1)
    x = np.r_[P + [0.1, 0.0, 0.0], Pv + [0.0, -v, 0.0]]
    cov = np.diag([1e-10] * 3 + [1e-14] * 3)
    mjd = [59950.0, 59951.2, 59990.4, 60100.1]
    site = ["807", "500", "807", "500"]
    both = S.ephemeris(fake_eph, "saturn", x, jd0, cov, mjd, site, nclones=20)
    for s in ("807", "500"):
        k = [i for i, q in enumerate(site) if q == s]
        one = S.ephemeris(fake_eph, "saturn", x, jd0, cov, [mjd[i] for i in k], s, nclones=20)
        for i, e in zip(k, one):
            b = both[i]
            assert b["site"] == s and abs(b["ra"] - e["ra"]) * 3600 < 1e-5 and abs(b["dec"] - e["dec"]) * 3600 < 1e-5
            assert abs(b["sigma_ra"] - e["sigma_ra"]) < 1e-5 and abs(b["sigma_dec"] - e["sigma_dec"]) < 1e-5
    with pytest.raises(ValueError):
        S.ephemeris(fake_eph, "saturn", x, jd0, cov, mjd, site[:2], nclones=5)
