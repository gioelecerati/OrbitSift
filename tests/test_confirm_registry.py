"""known.registry_check: is a candidate already in the user's registry? Row duplicates, the registry track's orbit at
our rows, our orbit at its rows, a pair inside a batch. All synthetic: one TNO-like orbit (from the arc of
tests/fixtures/known), positions made from it, nothing sent."""
import json
from pathlib import Path

import numpy as np
import pytest

from orbitsift import ades, known, orbit

FIX = json.loads((Path(__file__).parent / "fixtures" / "known" / "known_check.json").read_text())
SAY = dict(log=lambda *a: None)


@pytest.fixture(scope="module")
def truth():
    o = FIX["ours"]
    return orbit.fit(orbit.Arc(o["mjd"], o["ra"], o["dec"], o["sigma"], o["site"]), 15.0, 200.0)


def rows(o, mjd, dra=0.0, ddec=0.0):
    """Rows (as confirm keeps them) of orbit o at UTC MJDs, moved by (dra, ddec) ["] (scalars or per row), with 0.05"
    noise (exact positions give a zero-rms joint fit, which is a failure)."""
    mjd = np.asarray(mjd, float)
    ra, dec = orbit.predict(np.r_[o.x0, o.v0], o.t0, mjd, "W84")
    n = np.random.default_rng(int(mjd[0] * 100) % 2**32).normal(0, 0.05, (2, len(mjd)))
    dra, ddec = np.broadcast_to(dra, mjd.shape) + n[0], np.broadcast_to(ddec, mjd.shape) + n[1]
    return [dict(mid=float(m), ra=float(r) + x / 3600 / np.cos(np.radians(d)), dec=float(d) + y / 3600, sig=0.1, site="W84")
            for m, r, d, x, y in zip(mjd, ra[0], dec[0], dra, ddec)]


OURS = [59660.2, 59660.23, 59675.2, 59675.23, 60030.2, 60030.23, 60045.2, 60045.23]


def test_row_duplicate(truth, tmp_path):
    """A registry row 30 s and 0.8" from one of ours is a duplicate whatever the orbits say; read from a PSV folder."""
    ours = rows(truth, OURS)
    other = rows(truth, [OURS[2] + 30 / 86400], 0.8) + rows(truth, [61000.2, 61000.23], 3600.0)   # its other rows far away
    (tmp_path / "reg").mkdir()
    ades.write(tmp_path / "reg" / "a.psv", [(ades.header("J. Smith", ["A. Observer"]),
                                            [ades.row("REG1", r["mid"], r["ra"], r["dec"], 0.1, 0.1, 23.0, 0.2, "r") for r in other])])
    R = known.registry_check(ours, truth, [tmp_path / "reg"], **SAY)
    assert R["status"] == "checked" and R["duplicates"] == ["REG1"] and len(R["row_duplicates"][0]["rows"]) == 1


def test_forward_registry_orbit_at_our_rows(truth):
    """Our own orbit is wrong (30' off): only the registry track's orbit (a 2-year arc of the same object) predicts our
    rows; the joint fit of both sets then matches."""
    bad = orbit.Orbit(truth.x0 + [0.0, 0.5, 0.0], truth.v0, truth.t0, truth.cov, 0.0, 0, 0.0, 0.0, np.zeros((0, 2)))
    reg = {"REG2": rows(truth, [60400.2, 60400.23, 60415.2, 60415.23, 60770.2, 60770.23, 60785.2, 60785.23])}
    R = known.registry_check(rows(truth, OURS), bad, reg, **SAY)
    p = R["pairs"][0]
    assert p["rev_max"] > 600 and p["fwd_max"] < 600 and p["match"] and R["duplicates"] == ["REG2"]


def test_reverse_our_orbit_at_a_track_without_orbit(truth):
    """A registry track of 2 rows has no orbit of its own: our orbit at its rows finds it. An unrelated track (1 deg
    away) is not a pair."""
    reg = {"REG3": rows(truth, [60400.2, 60400.23]), "FAR": rows(truth, [60400.2, 60400.23, 60415.2, 60415.23], 3600.0)}
    R = known.registry_check(rows(truth, OURS), truth, reg, **SAY)
    assert [p["track"] for p in R["pairs"]] == ["REG3"] and R["pairs"][0]["fwd_max"] is None
    assert R["duplicates"] == ["REG3"] and R["pairs"][0]["rule"] == "strict"


def test_near_but_different_is_no_duplicate(truth):
    """Inside the 600" gate but 20" off, north on one night and south on the next: no orbit joins it to ours."""
    reg = {"NEAR": rows(truth, [60400.2, 60400.23, 60415.2, 60415.23], 0.0, [20.0, 20.0, -20.0, -20.0])}
    R = known.registry_check(rows(truth, OURS[:4]), truth, reg, **SAY)
    assert R["pairs"] and not R["pairs"][0]["match"] and R["duplicates"] == []


def test_pair_inside_a_batch(truth):
    """(d) two tracks of one batch are one object (two seasons), a third is another: each half finds the other."""
    B = {"T1": rows(truth, OURS), "T2": rows(truth, [60400.2, 60400.23, 60415.2, 60415.23]),
         "T3": rows(truth, [60400.2, 60400.23, 60415.2, 60415.23], 3600.0, 3600.0)}
    R = known.batch_check(B, **SAY)
    assert R["T1"]["duplicates"] == ["T2"] and R["T2"]["duplicates"] == ["T1"] and R["T3"]["duplicates"] == []
