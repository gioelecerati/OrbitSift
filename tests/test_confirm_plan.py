"""confirm: rows -> orbit and clones, the time convention of catalogue rows, the exposure plan (sel.plan_one + sel2.pick)."""
import numpy as np

from orbitsift import confirm as cf, expindex as E, orbit

RULE = cf.RULE


def _det():
    t = np.array([57000.1, 57000.15, 57001.1, 57030.1, 57060.1])
    x0, v0 = np.array([40.0 * np.cos(0.3), 40.0 * np.sin(0.3), 0.3]), np.array([-0.0005, 0.0015, 0.0])
    R, D = orbit.radec(x0[None], v0[None], 2457000.5, *orbit.observer(t, "W84"))
    return [[float(r), float(d), float(m), 22.0] for r, d, m in zip(R[0], D[0], t)]


def _table(st, mids, depth=30.0, band="r"):
    R, D = orbit.predict(np.array([st["state"]]), st["t0"], np.asarray(mids), "W84")
    cx, cy = E.GEOM[20]
    return E._arrays([E._row(f"c4d_{k}", "DECam", m, 90.0, band, r - cx / np.cos(np.radians(d)), d - cy, depth)
                      for k, (m, r, d) in enumerate(zip(mids, R[0], D[0]))])


def test_start_moves_catalogue_start_times_to_mid():
    det = _det()
    T = E._arrays([E._row("c4d_a", "DECam", det[0][2] + 45 / 86400, 90.0, "r", 0, 0, 23.0),     # row 0 = its start
                   E._row("c4d_b", "DECam", det[1][2], 90.0, "r", 0, 0, 23.0)])                  # row 1 = its mid
    st = cf.start(det, T=T)
    tc = {c["row"]: c for c in st["time_check"]}
    assert tc[0]["time_src"] == "start" and abs(tc[0]["moved_s"] - 45) < 1e-6 and tc[1]["time_src"] == "mid"
    assert tc[2]["time_src"] == "unmatched" and abs(st["used_mjd"][0] - (det[0][2] + 45 / 86400)) < 1e-9
    assert st["orbit"] is not None and len(st["S"]) == RULE["clones"] and abs(st["H"] - (22 - 5 * np.log10(40 * 39))) < 1.0


def test_plan_cuts_unused_snr_and_testable():
    st = cf.start(_det())
    mids = [57000.1 + 0.3, 57002.0, 57002.02, 57002.04, 57005.0, 57040.0]
    pl = cf.plan(st, _table(st, mids), RULE)
    got = [x["exposure"] for x in pl["exposures"]]
    assert "c4d_0" not in got                                    # 0.3 d from a row: not unused
    assert sum(x["night"] == pl["exposures"][0]["night"] for x in pl["exposures"]) <= 2      # <= 2 per night
    assert pl["testable"] and pl["n_eligible_nights"] == 3
    shallow = cf.plan(st, _table(st, mids, depth=18.0), RULE)
    assert shallow["exposures"] == [] and not shallow["testable"]          # predicted S/N < 3


def test_pick_round_robin_over_oppositions_and_cap():
    by = {}
    for n, snr in [(10, 9.0), (11, 8.0), (12, 7.0), (500, 3.5), (501, 3.4), (900, 5.0)] + [(13 + k, 4.0) for k in range(8)]:
        by[n] = [dict(exposure=f"e{n}_{j}", night=n, mid=n + 0.1 * j, snr_pred=snr) for j in range(2)]
    take = cf._pick(by, set(), RULE)
    nights = [x["night"] for x in take]
    assert len(take) == 12 and len(set(nights)) == 6
    assert {10, 900, 500} <= set(nights)                         # every opposition gets its best night first
    have = cf._pick(by, {"e501_0"}, RULE)
    assert "e501_0" in [x["exposure"] for x in have]             # measured before: taken first
