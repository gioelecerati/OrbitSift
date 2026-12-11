import numpy as np
import pytest

from orbitsift import orbit


def observe(state, t0, mjd, noise, rng):
    ra, dec = orbit.predict(state, t0, mjd)
    ra, dec = ra[0], dec[0]
    return (ra + rng.normal(0, noise, len(mjd)) / 3600 / np.cos(np.radians(dec)),
            dec + rng.normal(0, noise, len(mjd)) / 3600)


@pytest.mark.parametrize("a,e,i", [(30.0, 0.05, 5.0), (45.0, 0.2, 25.0), (150.0, 0.3, 12.0)])
def test_fit_round_trip(a, e, i):
    """Synthetic TNO, 7 nights over two oppositions, 0.05" noise: the fit recovers distance and predicts
    two years ahead to well under an arcsec."""
    rng = np.random.default_rng(int(a))
    t0 = 2458000.5
    truth = orbit.state_from_elements(a, e, i, 80.0, 40.0, 10.0, t0)
    mjd = 58000 + np.array([0, 1, 30, 60, 365, 366, 395.0])
    arc = orbit.Arc(mjd, *observe(truth, t0, mjd, 0.05, rng), sigma=0.05)
    fit = orbit.fit(arc)
    assert fit is not None and fit.bound
    assert fit.rms < 0.08
    jd, _ = orbit.observer([mjd[3]])
    true_x = orbit.kepler(truth[:3], truth[3:], jd - t0)[0, 0]
    fit_x = orbit.kepler(fit.x0, fit.v0, jd - fit.t0)[0, 0]
    assert abs(np.linalg.norm(fit_x) / np.linalg.norm(true_x) - 1) < 0.03
    later = mjd + 800
    ra_t, dec_t = orbit.predict(truth, t0, later)
    ra_f, dec_f = orbit.predict(fit.state, fit.t0, later)
    err = np.hypot((ra_f - ra_t) * np.cos(np.radians(dec_t)), dec_f - dec_t) * 3600
    assert err.max() < 2.0, err


def test_elements_round_trip():
    t0 = 2459000.5
    el = (42.0, 0.1, 7.0, 120.0, 250.0, 33.0)
    s = orbit.state_from_elements(*el, t0)
    h = orbit.helio_elements(s[:3], s[3:], t0)
    assert np.allclose([h[k] for k in ("a", "e", "i", "node", "peri", "M")], el, atol=1e-6)


def test_kepler_conserves_elements():
    s = orbit.state_from_elements(40.0, 0.25, 10.0, 30.0, 60.0, 90.0, 2459000.5, helio=False)
    x = orbit.kepler(s[:3], s[3:], np.array([0.0, 3000.0, 20000.0]))[0]
    v = (orbit.kepler(s[:3], s[3:], np.array([1e-3, 3000.001, 20000.001]))[0] - x) / 1e-3
    a = [orbit.elements(x[k], v[k])["a"] for k in range(3)]
    assert np.allclose(a, a[0], rtol=1e-5)


def test_ranging_samples_are_bound_and_cover_truth():
    rng = np.random.default_rng(3)
    t0 = 2458000.5
    truth = orbit.state_from_elements(40.0, 0.1, 8.0, 10.0, 20.0, 30.0, t0)
    mjd = 58000 + np.array([0, 1, 7, 14.0])
    arc = orbit.Arc(mjd, *observe(truth, t0, mjd, 0.05, rng), sigma=0.05)
    fit = orbit.fit(arc, r_min=25, r_max=60)
    S = orbit.sample(arc, fit, 200, grid=11)
    assert all(orbit.is_bound(s[:3], s[3:]) for s in S)
    r = np.linalg.norm(S[:, :3], axis=1)
    assert r.min() < np.linalg.norm(orbit.kepler(truth[:3], truth[3:], arc.t0 - t0)[0, 0]) < r.max()


def test_fit_unsorted_arc():
    """2014 QX441 on 5 NSC DR2 nights in link order (latest first): the starting velocity must come from
    the time order, not the point order (it used to be ~100 AU/day and the fit raised)."""
    mjd = [58375.17766368917, 58374.171214623515, 58369.21419070333, 58364.37915771473, 58363.392305203684]
    ra = [18.40725869617906, 18.42638220289016, 18.517096176839022, 18.599479413612055, 18.61551507614832]
    dec = [-7.638974222609511, -7.630059691451706, -7.585943365164002, -7.542859701017181, -7.53411191051156]
    a = orbit.fit(orbit.Arc(mjd, ra, dec))
    o = np.argsort(mjd)
    b = orbit.fit(orbit.Arc(np.array(mjd)[o], np.array(ra)[o], np.array(dec)[o]))
    assert a is not None and a.rms < 0.05 and abs(a.r - b.r) < 0.5


def test_frames_round_trip():
    """convert between equatorial/ecliptic and barycentric/heliocentric, and elements agree in every frame."""
    t0 = 2459000.5
    s = orbit.state_from_elements(42.0, 0.1, 7.0, 120.0, 250.0, 33.0, t0)          # barycentric equatorial
    for frame in (orbit.EQUATORIAL, orbit.ECLIPTIC):
        for center in (orbit.BARYCENTRIC, orbit.HELIOCENTRIC):
            c = orbit.convert(s, t0, frame, center)
            assert np.allclose(orbit.convert(c, t0, orbit.EQUATORIAL, orbit.BARYCENTRIC, frame, center), s, rtol=0, atol=1e-13)
            assert np.allclose(orbit.state_from_elements(42.0, 0.1, 7.0, 120.0, 250.0, 33.0, t0, frame=frame, center=center), c,
                               rtol=0, atol=1e-13)
    ecl = orbit.convert(s, t0, orbit.ECLIPTIC)
    assert abs(np.degrees(np.arcsin(ecl[2] / np.linalg.norm(ecl[:3])))) < 7.5          # ecliptic latitude <= i
    a, b = orbit.elements(s[:3], s[3:]), orbit.elements(ecl[:3], ecl[3:], frame=orbit.ECLIPTIC)
    assert all(np.isclose(a[k], b[k], atol=1e-9) for k in ("a", "e", "i", "node", "peri", "M"))
    h = orbit.convert(s, t0, orbit.ECLIPTIC, orbit.HELIOCENTRIC)
    el = orbit.elements(h[:3], h[3:], orbit.GM_SUN, orbit.ECLIPTIC, orbit.HELIOCENTRIC)
    assert el["center"] == "heliocentric" and el["frame"] == "ecliptic"
    assert np.allclose([el[k] for k in ("a", "e", "i", "node", "peri", "M")], [42.0, 0.1, 7.0, 120.0, 250.0, 33.0], atol=1e-6)
    assert orbit.helio_elements(s[:3], s[3:], t0)["center"] == "heliocentric"


def test_ranging_reaches_narrow_valley():
    """Trojan-like object at 28 AU, 8 nights over 58 days: the (r, vr) chi2 valley is ~0.006 AU wide and
    diagonal, far narrower than the first grid. The cloud must reach its floor and, a year later, bracket
    the true position (it used to raise on an empty node set, or sit off the valley floor and miss it)."""
    rng = np.random.default_rng(7)
    t0 = 2458370.5
    truth = orbit.state_from_elements(30.1, 0.06, 11.0, 300.0, 200.0, 100.0, t0)
    mjd = 58366 + np.array([0, 3, 28, 32, 32.01, 40, 57, 58.0])
    arc = orbit.Arc(mjd, *observe(truth, t0, mjd, 0.1, rng), sigma=0.15)
    fit = orbit.fit(arc)
    S = orbit.sample(arc, fit, 500, grid=15)
    chi2 = (arc.residuals_many([(s[:3], s[3:]) for s in S[1:]]) ** 2).sum(1)
    assert chi2.min() < fit.chi2 + 3
    later = [mjd[0] - 300, mjd[0] - 290]
    ra, dec = orbit.predict(S, fit.t0, later)
    rt, dt = orbit.predict(truth, t0, later)
    for k in range(2):
        x = ((ra[:, k] - rt[0, k] + 180) % 360 - 180) * np.cos(np.radians(dt[0, k])) * 3600
        y = (dec[:, k] - dt[0, k]) * 3600
        _, vec = np.linalg.eigh(np.cov(x, y))
        p = np.c_[x, y] @ vec                                  # truth at the origin, cloud principal axes
        lo, hi = np.percentile(p, [2.5, 97.5], axis=0)
        assert (lo < 0).all() and (hi > 0).all(), (lo, hi)


def comet_state(r, vfac):
    """Barycentric state at distance r [AU] moving at vfac x the escape speed (1: parabolic, > 1: hyperbolic)."""
    x = r * orbit.unit(40.0, 10.0)
    d = np.cross(x, [0.3, -0.2, 1.0])
    d /= np.linalg.norm(d)
    return np.r_[x, vfac * np.sqrt(2 * orbit.GM_BARY / r) * (0.8 * d - 0.6 * x / r)]


@pytest.mark.parametrize("r,vfac,mjd", [(4.0, 1.3, [0, 1, 5, 12, 20, 30, 40.0]),               # hyperbolic, e ~ 2, at 4 AU
                                        (25.0, 1.0, [0, 1, 30, 60, 365, 366, 395, 425.0])])    # parabolic, two seasons
def test_fit_unbound(r, vfac, mjd):
    """bound=False finds parabolic and hyperbolic orbits (r_min down to 1 AU); the default bound fit cannot fit them."""
    rng = np.random.default_rng(7)
    t0 = 2460000.5
    s = comet_state(r, vfac)
    mjd = 60000 + np.array(mjd)
    arc = orbit.Arc(mjd, *observe(s, t0, mjd, 0.05, rng), sigma=0.05)
    o = orbit.fit(arc, r_min=1.0, bound=False)
    e = orbit.elements(s[:3], s[3:])["e"]
    assert o.rms < 0.06 and abs(o.r / r - 1) < 0.05 and abs(o.elements()["e"] - e) < 0.01 and not (e > 1.01 and o.bound)
    b = orbit.fit(arc, r_min=1.0)
    assert b is None or b.rms > 5
    S = orbit.sample(arc, o, 50, bound=False)
    assert len(S) > 1 and not all(orbit.is_bound(x[:3], x[3:]) for x in S)


def test_link_distance_refit_free():
    """A link's distance is a starting point, not a constraint: kepler_test (vet) refits r and vr freely, so a linker
    distance 20% off still passes, where the fixed-distance node (r from the linker, vr = 0) misses by arcseconds."""
    rng = np.random.default_rng(3)
    t0 = 2458000.5
    truth = orbit.state_from_elements(42.0, 0.1, 8.0, 80.0, 40.0, 10.0, t0)
    mjd = 58000 + np.array([0, 1, 20, 40, 60.0])
    arc = orbit.Arc(mjd, *observe(truth, t0, mjd, 0.05, rng), sigma=0.05)
    r_link = 0.8 * np.linalg.norm(truth[:3])
    node = arc.fit_node(r_link, 0.0)
    assert np.sqrt(node.chi2 / (2 * len(arc))) * 0.05 > 0.2
    assert orbit.kepler_test(arc, 0.2, r_guess=r_link)["passed"]


def test_kepler_hyperbolic_long_dt():
    """3000 hyperbolic orbits (e 1.01-5, q 0.5-50 AU, start within 2000 d of perihelion, dt +-2000 d) agree with the
    hyperbolic Kepler equation solved in the perihelion frame to < 1e-9 AU (the old first guess, sqrt(GM) dt / r0, gave
    up to 1e44 AU from small r0 at long dt), alone and in one batch."""
    gm, n = orbit.GM_BARY, 3000
    rng = np.random.default_rng(11)
    e, q = rng.uniform(1.01, 5, n), rng.uniform(0.5, 50, n)
    tau, dt = rng.uniform(-2000, 2000, n) * rng.uniform(0, 1, n) ** 3, rng.uniform(-2000, 2000, n)

    def hyp(t):
        a = q / (e - 1)
        m = np.sqrt(gm / a ** 3) * t
        F = np.arcsinh(m / e)
        for _ in range(100):
            F = F - (e * np.sinh(F) - F - m) / (e * np.cosh(F) - 1)
        Fd, b = np.sqrt(gm / a ** 3) / (e * np.cosh(F) - 1), a * np.sqrt(e * e - 1)
        return (np.stack([a * (e - np.cosh(F)), b * np.sinh(F), 0 * F], -1),
                np.stack([-a * np.sinh(F) * Fd, b * np.cosh(F) * Fd, 0 * F], -1))

    R = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    rot = lambda y: np.einsum("kij,kj->ki", R, y)
    (x0, v0), ref = hyp(tau), rot(hyp(tau + dt)[0])
    x0, v0 = rot(x0), rot(v0)
    one = np.array([orbit.kepler(x0[k], v0[k], [dt[k]])[0, 0] for k in range(n)])
    assert np.nanmax(np.linalg.norm(one - ref, axis=1)) < 1e-9 and np.isfinite(one).all()
    batch = orbit.kepler(x0, v0, dt[:, None])[:, 0]
    assert np.nanmax(np.linalg.norm(batch - ref, axis=1)) < 1e-9 and np.isfinite(batch).all()
