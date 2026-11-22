"""Same-exposure rule of known.joint (22 Nov 2026). Built from the 12 PUBLISHED MPC rows of 2016 GR397 (get-obs, public) and
synthetic copies of them standing in for "our" rows: no undesignated data."""
import json
from pathlib import Path

import numpy as np
from astropy.time import Time

from orbitsift import known, orbit

ROWS = json.loads((Path(__file__).parent / "fixtures" / "known" / "getobs_2016_GR397.json").read_text())


def _ours(T, dt_s=0.3, ddec=0.2, stn=None):
    """Synthetic re-measurements of published rows: the same exposure, mid-time dt_s later, ddec arcsec north."""
    mjd = np.array([t["mjd"] for t in T]) + dt_s / 86400
    return orbit.Arc(mjd, [t["ra"] for t in T], np.array([t["dec"] for t in T]) + ddec / 3600, 0.05,
                     np.array([stn or t["stn"] for t in T], dtype=object))


def test_same_exposure_pairs_are_merged_and_nothing_else():
    T = known.their_rows(ROWS)
    assert len(T) == 12 and {t["stn"] for t in T} == {"T09"}
    arc = _ours(T[:11])
    keep, shared = known.same_exposure(arc, T)
    assert len(shared) == 11 and len(keep) == 1 and keep[0]["mjd"] == T[11]["mjd"]
    assert all(s[2] <= 0.25 for s in shared)
    for bad in (_ours(T[:11], stn="W84"), _ours(T[:11], dt_s=10.0), _ours(T[:11], ddec=2.0)):   # other station, 10 s, 2": not the same exposure
        assert len(known.same_exposure(bad, T)[1]) == 0


def test_joint_counts_a_shared_exposure_once():
    T = known.their_rows(ROWS)
    arc = _ours(T[:11])
    o = orbit.fit(arc, 15.0, 200.0)
    assert o is not None
    j = known.joint(arc, o, ROWS)
    assert j["n_shared"] == 11 and j["count"] == 11 + 1 and j["match"], j
    only = known.joint(_ours(T), o, ROWS)                     # every published row is one of ours
    assert only["match"] and only["rule"] == "same_exposure" and only["n_shared"] == 12
