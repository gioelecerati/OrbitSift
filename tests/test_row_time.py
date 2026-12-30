"""An NSC object row belongs to one exposure and keeps its own time."""
import numpy as np

from orbitsift import catalog, lov, precovery

S = 1 / 86400
T = 57000.0
EX = dict(name=np.array(["a", "b", "c"]), mjd=T + np.array([0, 108, 216]) * S, exptime=np.full(3, 80.0), filt=np.array(["g", "r", "r"]),
          ra=np.full(3, 10.5), dec=np.full(3, 0.5), depth=np.full(3, 24.0))


def rows():
    """One detection in b; the mean of a and b (g and r magnitudes); one row far from every exposure."""
    n = 3
    O = {k: np.full(n, np.nan) for k in catalog.ORPHAN_FLOATS}
    O.update(id=np.array(["one", "mean", "far"]), static=np.zeros(n, bool), ra=np.full(n, 10.5), dec=np.array([0.5, 0.5003, 0.5]),
             mjd=T + np.array([108 * S, 54 * S, 0.1]), fwhm=np.ones(n), flags=np.zeros(n), rmag=np.full(n, 22.0),
             gmag=np.array([np.nan, 22.9, np.nan]), ndet=np.array([1.0, 2, 1]))
    return O


def test_row_exposure():
    assert catalog.row_exposure(rows(), EX).tolist()[0] == 1 and catalog.row_exposure(rows(), EX)[2] == -1
    assert catalog.row_exposure(rows(), {k: v[:0] for k, v in EX.items()}).tolist() == [-1, -1, -1]


def test_lov_nsc_keeps_the_row_time(monkeypatch):
    monkeypatch.setattr(catalog, "orphan_arrays", lambda box: rows())
    monkeypatch.setattr(catalog, "exposures", lambda box: EX)
    d = lov.nsc((10, 11, 0, 1), T - 1, T + 1)
    assert np.allclose((d["mjd"] - T) / S, [148, 94], atol=0.01) and np.isfinite(d["mag"]).all()


def test_search_counts_a_row_once(monkeypatch):
    monkeypatch.setattr(catalog, "orphan_arrays", lambda box: rows())
    RA = 10.5 + np.linspace(-1e-3, 1e-3, 50)[:, None] * np.ones(3)
    cov = dict(ix=np.arange(3), mid=EX["mjd"] + 40 * S, pin=np.ones(3), pdet=np.ones(3), RA=RA, DE=np.full((50, 3), 0.5))
    monkeypatch.setattr(precovery, "plan", lambda *a: dict(ex=EX, cov=cov, p=np.ones(3), sel=np.arange(3), todo=[(dict(box=None), 1.0)]))
    got = []
    monkeypatch.setattr(precovery, "_grow", lambda arc, S_, c, *a: (got.append(c), None) and ([c], None))
    precovery.search(None, None, {"r": 22.0, "g": 22.9}, log=lambda *a: None)
    assert sorted(c["id"] for c in got) == ["mean", "one"]
    assert np.allclose([(c["mid"] - T) / S for c in sorted(got, key=lambda c: c["id"])], [94, 148], atol=0.01)
