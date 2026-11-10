"""unused: the pass / fail rule, the control tracks and the eligibility of exposures (synthetic, offline)."""
import numpy as np

from orbitsift import catalog, orbit, unused


def test_verdict_rule():
    assert unused.verdict([6, 4, 2, 7], [1, 1, 1, 1])["verdict"] == "pass"        # f_det 0.75, stack 9.5
    assert unused.verdict([0.5, -1, 1, 0], [1, 1, 1, 1])["verdict"] == "fail"
    assert unused.verdict([9, 9], [1, 1])["verdict"] == "inconclusive"            # N < 3
    v = unused.verdict([3, 3, 0, np.nan], [0, 0, 0, 0])
    assert v["n"] == 3 and abs(v["f_det"] - 2 / 3) < 1e-12 and abs(v["stack"] - 6 / np.sqrt(3)) < 1e-12


def test_summarize_counts_control_tracks():
    rng = np.random.default_rng(2)
    rows = [dict(status="ok", snr=8.0, margin=1.0, ctl=rng.normal(0, 1, 32)) for _ in range(5)] + [dict(status="masked")]
    s = unused.summarize(rows)
    assert s["verdict"] == "pass" and s["controls"] == 32 and s["controls_pass"] == 0 and s["masked"] == 1


def test_eligible_drops_used_shallow_and_off_field(monkeypatch):
    t0 = 2457000.5
    x = orbit.state_from_elements(44.0, 0.05, 5.0, 100.0, 200.0, 50.0, t0)
    S = np.vstack([x, x + np.random.default_rng(1).normal(0, 1e-9, (20, 6))])
    mjd = np.array([57100.0, 57101.0, 57102.0, 57103.0])
    ra, dec = orbit.predict(S[:1], t0, mjd + 45 / 86400, "W84")
    ex = dict(name=np.array(["c4d_a", "c4d_b", "c4d_c", "c4d_d"]), mjd=mjd, ra=ra[0] + np.r_[0, 0, 0, 3.0], dec=dec[0],
              filt=np.array(["r"] * 4), exptime=np.full(4, 90.0), depth=np.array([23.5, 23.5, 21.9, 23.5]))
    monkeypatch.setattr(catalog, "exposures", lambda box: ex)
    out = unused.eligible(S, t0, 22.0, used_mjd=[57101.0 + 40 / 86400], start="2015-03-01", end="2015-04-30")
    assert [e["name"] for e in out] == ["c4d_a"]        # b used, c too shallow (margin 0.2 < 0.3), d off the field
