"""The batched / array code paths give the same bits as the one-at-a-time code they replace."""
import csv
import gzip

import numpy as np
import pytest

from orbitsift import catalog, link, orbit


def tno_states(n, seed=0):
    rng = np.random.default_rng(seed)
    t0 = 2458000.5
    out = [orbit.state_from_elements(rng.uniform(30, 80), rng.uniform(0, 0.4), rng.uniform(0, 40), rng.uniform(0, 360),
                                     rng.uniform(0, 360), rng.uniform(0, 360), t0) for _ in range(n)]
    return np.array(out), t0


def test_kepler_rows_equal_single_calls():
    S, t0 = tno_states(20)
    S[3, 3:] *= 2.5                                          # one hyperbolic state
    dt = np.linspace(-3000, 3000, 41)
    many = orbit.kepler(S[:, :3], S[:, 3:], dt, rows=True)
    one = np.array([orbit.kepler(s[:3], s[3:], dt)[0] for s in S])
    assert np.array_equal(many, one)


def test_residuals_many_equal_residuals():
    S, t0 = tno_states(1, 1)
    mjd = 58000 + np.array([0, 1, 30, 60, 365.0])
    ra, dec = orbit.predict(S[0], t0, mjd)
    arc = orbit.Arc(mjd, ra[0], dec[0])
    p = arc.to_p6(*arc.from_p6(arc.to_p6(S[0, :3], S[0, 3:])))
    states = [arc.from_p6(p + d) for d in np.random.default_rng(2).normal(0, 1e-3, (9, 6))]
    assert np.array_equal(arc.residuals_many(states), np.array([arc.residuals(*s) for s in states]))


def test_fit_many_equals_fit():
    rng = np.random.default_rng(4)
    t, E, movers = link.synthetic_movers(rng, 6, 20.0, -10.0, 57000 + np.array([0, 2, 30, 60, 365, 367, 395.0]))
    th = np.array([m[1] + rng.normal(0, 0.1 * link.AS, m[1].shape) for m in movers])
    sets = [np.sort(rng.choice(7, 5, replace=False)) for _ in movers]
    P, R = link.fit_many(np.array([x[s] for x, s in zip(th, sets)]), np.array([t[s] for s in sets]),
                         np.array([E[s] for s in sets]), 1 / 60, 0.01, 0.2)
    for x, s, p, r in zip(th, sets, P, R):
        p1, r1, _ = link.fit(x[s], t[s], E[s], 1 / 60, 0.01, 0.2)
        assert np.array_equal(p, p1) and r == r1


def test_orphan_arrays_equal_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBITSIFT_CACHE", str(tmp_path))
    box = (10.0, 11.0, -5.0, -4.0)
    head = ["id", "ra", "dec", "mjd", "deltamjd", "ndet", "gmag", "rmag", "imag", "zmag", "ymag", "vrmag", "class_star",
            "fwhm", "flags", "gaia", "ls"]
    rng = np.random.default_rng(5)
    path = tmp_path / "nsc" / f"orphans_{catalog._tag(box)}_0.6.csv.gz"
    path.parent.mkdir()
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for k in range(300):
            r = [f"o{k}"] + [repr(float(x)) for x in rng.uniform(0, 30, 14)] + [rng.choice(["", "123"]), rng.choice(["", "9"])]
            r[7] = "" if k % 7 == 0 else r[7]
            w.writerow(r if k % 50 else r[:12])              # short rows: missing fields
    rows = catalog.orphans(box)
    from orbitsift import _native
    lib = _native.lib
    try:
        _native.lib = None
        py = catalog._parse_orphans(path)
    finally:
        _native.lib = lib
    for A in (py, catalog.orphan_arrays(box), catalog.orphan_arrays(box)):   # Python, (native) parse, .npz
        assert A["id"].tolist() == [r["id"] for r in rows]
        assert A["static"].tolist() == [bool(r["gaia"] or r["ls"]) for r in rows]
        for k in catalog.ORPHAN_FLOATS:
            ref = np.array([float(r[k]) if r[k] else np.nan for r in rows])
            assert np.array_equal(A[k], ref, equal_nan=True), k


def test_native_kernels_match_numpy():
    """The Rust kernels against the numpy code: bit for bit where numpy's cos/sin/pow are the platform libm."""
    import math

    import pytest

    from orbitsift import _native
    lib = _native.lib
    if lib is None:
        pytest.skip("orbitsift-native not installed")
    x = np.linspace(1e-6, 30, 5001)
    same_libm = all(np.array_equal(f(x), [g(v) for v in x.tolist()]) for f, g in ((np.cos, math.cos), (np.sin, math.sin)))
    S, t0 = tno_states(64, 7)
    S[5, 3:] *= 3                                            # hyperbolic
    jd, obs = orbit.observer(56000 + np.sort(np.random.default_rng(8).uniform(0, 3000, 300)))
    out = {}
    try:
        for name, l in (("numpy", None), ("native", lib)):
            _native.lib = l
            out[name] = [f(rows) for rows in (False, True) for f in (
                lambda r: orbit.radec(S[:, :3], S[:, 3:], t0, jd, obs, rows=r),
                lambda r: orbit.radec(S[:1, :3], S[:1, 3:], t0, jd[:5], obs[:5], rows=r),
                lambda r: orbit.kepler(S[:, :3], S[:, 3:], jd - t0, rows=r))]
    finally:
        _native.lib = lib
    arc = orbit.Arc(58000 + np.array([0, 1, 30.0]), [20.0, 20.01, 20.2], [-10.0, -10.01, -10.1])
    for name, l in (("numpy", None), ("native", lib)):
        _native.lib = l
        out[name] += [np.r_[arc.state(q, r, vr)] for q, r, vr in ((np.array([1.5, -2.0, 30.0, -7.0]), 41.0, 0.3),
                                                                 ([0, 0, 0, 0], 15.0, 0), (np.zeros(4), 120.0, -2.5))]
    _native.lib = lib
    a, b = (np.concatenate([np.ravel(v) for v in out[k]]) for k in ("numpy", "native"))
    assert np.array_equal(a, b) if same_libm else np.allclose(a, b, rtol=1e-12, atol=1e-9)


def test_native_link_matches_numpy():
    """link() with the Rust mid-night search gives the same links, bit for bit, as the numpy search."""
    import pytest

    from orbitsift import _native
    from test_link import DEC0, RA0, synthetic_field
    lib = _native.lib
    if lib is None:
        pytest.skip("orbitsift-native not installed")
    d, _, _ = synthetic_field(np.random.default_rng(11), n_movers=4, n_background=600)
    try:
        _native.lib = None
        a = link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40)
    finally:
        _native.lib = lib
    b = link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40)
    assert len(a) >= 4 and a == b


def test_kdtree_ball_rule():
    """The native mid-night search counts a detection when dx^2 + dy^2 <= tol^2. scipy's kd-tree agrees
    except within ~1e-15 (relative) of tol, where its node bounds decide; the native code hands any
    distance within 1e-9 of tol back to the kd-tree."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(12)
    tol = 2.04e-4
    Q = rng.uniform(-0.01, 0.01, (4000, 2))
    a = rng.uniform(0, 2 * np.pi, 4000)
    P = Q + tol * np.c_[np.cos(a), np.sin(a)] * (1 + rng.integers(-4, 5, 4000)[:, None] * 2.2e-16)
    P = np.r_[P, Q + tol * np.c_[np.cos(a), np.sin(a)] * rng.uniform(0.9, 1.1, (4000, 1))]
    tr = cKDTree(P)
    for n, got in enumerate(tr.query_ball_point(Q, tol)):
        d = Q[n] - P
        d2 = d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]
        clear = np.abs(d2 - tol * tol) > 1e-9 * tol * tol
        assert set(got) & set(np.flatnonzero(clear)) == set(np.flatnonzero(clear & (d2 <= tol * tol)))


def test_trackstack_without_native_kernels_clear_error(monkeypatch):
    """No numpy fallback: without the extension (or with one built before trackstack) every entry point says so."""
    from orbitsift import trackstack
    monkeypatch.setattr(trackstack, "lib", None)
    for f in (lambda: trackstack.nms(np.zeros((1, 2)), np.zeros((1, 2)), 1, 1.0),
              lambda: trackstack.night_lookup(np.zeros((1, 3)), np.zeros((1, 3)), 0.0, 1.0, []),
              lambda: trackstack.Stack([], np.zeros((1, 1)), np.zeros((1, 1)), [0])):
        with pytest.raises(ImportError, match="orbitsift_native"):
            f()


def test_old_native_extension_is_not_used(monkeypatch):
    """An orbitsift-native older than 0.1.1 (no stack_scan, or an older version number) is not used: it still has the
    hyperbolic Kepler bug. One warning, numpy instead."""
    import importlib
    import importlib.metadata
    import sys
    import types
    from orbitsift import _native
    old = types.ModuleType("orbitsift_native")
    old.kepler = lambda *a: None
    monkeypatch.setitem(sys.modules, "orbitsift_native", old)
    monkeypatch.delenv("ORBITSIFT_NATIVE", raising=False)
    try:
        for ver in ("0.1.1", "0.1.0"):              # 0.1.1 without stack_scan; 0.1.0 with it
            monkeypatch.setattr(importlib.metadata, "version", lambda name, v=ver: v)
            with pytest.warns(RuntimeWarning, match="rebuild"):
                importlib.reload(_native)
            assert _native.lib is None
            old.stack_scan = None
    finally:
        monkeypatch.undo()
        importlib.reload(_native)


def test_trackstack_inject_ra_wrap():
    """trackstack.inject (numpy): a cloud straddling RA 0/360 gives the injections of the same cloud moved away from 0."""
    from orbitsift import trackstack
    rng = np.random.default_rng(1)
    n = 40
    ra = (rng.uniform(-1, 1, n) / 3600)[None] + np.array([[0.0], [0.0003]])          # within ~1" of RA 0, two exposures
    de = np.tile(rng.uniform(-1, 1, n) / 3600, (2, 1))
    Z0, S0 = rng.normal(0, 1, (2, n)), np.ones((2, n))
    T0, fam, season = np.ones(n), np.zeros(n, int), np.array([2015, 2016])
    run = lambda r: trackstack.inject(np.random.default_rng(3), 6, Z0, S0, T0, r, de, season, fam, 1, np.ones(2))
    a, b = run(ra % 360), run(ra + 10.0)
    assert [x["j"] for x in a] == [x["j"] for x in b]
    assert all(abs(x["Tinj"][k] - y["Tinj"][k]) < 1e-6 for x, y in zip(a, b) for k in x["Tinj"])
