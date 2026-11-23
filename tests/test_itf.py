"""itf: an ITF tracklet made from the orbit of 2014 QX441 is found by the search, a decoy with the wrong rate is not,
and the shifted controls find nothing (synthetic 80-column MPC lines, offline)."""
import json
from pathlib import Path

import numpy as np

from orbitsift import itf, orbit

FIX = Path(__file__).resolve().parents[1] / "benchmarks" / "fixtures"


def mpc_line(trk, mjd, ra, dec, stn="I41"):
    """One MPC 80-column optical line: trk 6-12, note 15, date 16-32, RA 33-44, Dec 45-56, mag 66-71, station 78-80."""
    from astropy.time import Time
    y, m, d = (int(x) for x in Time(np.floor(mjd), format="mjd").strftime("%Y %m %d").split())
    h, s_, a = ra / 15, ("-" if dec < 0 else "+"), abs(dec)
    line = (f"     {trk:<7s}  C{y:04d} {m:02d} {d + mjd % 1:09.6f}{int(h):02d} {int(h * 60 % 60):02d} {h * 3600 % 60:06.3f}"
            f"{s_}{int(a):02d} {int(a * 60 % 60):02d} {a * 3600 % 60:05.2f}         21.5 r      {stn}")
    assert len(line) == 80, len(line)
    return line


def test_itf_finds_the_tracklet_of_the_orbit(tmp_path):
    a = json.loads((FIX / "qx441_arc.json").read_text())
    arc = orbit.Arc(a["mjd"], a["ra"], a["dec"], 0.1)
    o = orbit.fit(arc)
    t = 58390.2 + np.array([0.0, 0.03, 0.06])                      # 2018 Sep 23, three points over 1.4 h
    R, D = orbit.predict(o.state[None], o.t0, t, "I41")
    lines = [mpc_line("TRUE01", m, r, d) for m, r, d in zip(t, R[0], D[0])]
    lines += [mpc_line("DECOY1", m, r + 2e-4 * k, d) for k, (m, r, d) in enumerate(zip(t, R[0], D[0]))]   # ~25"/h too fast
    (tmp_path / "itf.txt").write_text("\n".join(lines) + "\n")
    Z = itf.load(tmp_path / "itf.txt")
    Z2 = itf.load(tmp_path / "itf.txt")                            # again, from the .npz (no pickle)
    assert list(Z2["trk"]) == list(Z["trk"]) and all(np.array_equal(a, b) for a, b in zip(Z2["pts"], Z["pts"]))
    assert sorted(Z["trk"]) == ["DECOY1", "TRUE01"]
    r = itf.search(arc, Z, samples=500)
    assert [h["trk"] for h in r["hits"]] == ["TRUE01"] and r["hits"][0]["rms"] < 0.2 and r["controls"] == [0, 0]


def test_a_failed_joint_fit_is_unconverged_not_a_non_hit(tmp_path, monkeypatch):
    """The tracklet's joint fit fails (orbit.fit raising, as a capped or stalled fit would): the search lists it as
    unconverged instead of dropping it, and the arc's own fit still works."""
    a = json.loads((FIX / "qx441_arc.json").read_text())
    arc = orbit.Arc(a["mjd"], a["ra"], a["dec"], 0.1)
    o = orbit.fit(arc)
    t = 58390.2 + np.array([0.0, 0.03, 0.06])
    R, D = orbit.predict(o.state[None], o.t0, t, "I41")
    (tmp_path / "itf.txt").write_text("\n".join(mpc_line("TRUE01", m, r, d) for m, r, d in zip(t, R[0], D[0])) + "\n")
    Z = itf.load(tmp_path / "itf.txt")
    fit = orbit.fit

    def failing(arc_, *k, **kw):
        if len(arc_) > len(arc):
            raise ValueError("evaluation cap reached")
        return fit(arc_, *k, **kw)
    monkeypatch.setattr(itf.orbit, "fit", failing)
    r = itf.search(arc, Z, samples=500)
    assert r["hits"] == [] and r["fits"] == 1 and r["unconverged"] == ["TRUE01"]
