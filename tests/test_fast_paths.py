"""The batched / array code paths give the same bits as the one-at-a-time code they replace."""
import numpy as np

from orbitsift import orbit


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
