import numpy as np

from orbitsift import dynamics, orbit

EPOCH = 2461200.5
TN53 = (30.27173372567155, 0.07037824859610423, 24.99960356378421, 9.304773057031948, 86.41521750627403, 324.8745321844738)


def rotated_neptune(deg):
    """Neptune's heliocentric state rotated by ``deg`` about the ecliptic pole (barycentric ICRS)."""
    X, W = dynamics.planets(EPOCH)
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    x = X[0] + R @ (X[4] - X[0])
    v = W[0] + R @ (W[4] - W[0])
    return np.r_[orbit.ECL.T @ x, orbit.ECL.T @ v]


def test_synthetic_l4_trojan_librates():
    R = dynamics.libration(EPOCH, [rotated_neptune(60.0), rotated_neptune(300.0)], kyr=10, rtol=1e-9)
    l4, l5 = R["clones"]
    assert l4["cls"] == "L4" and abs(l4["centre"] - 60) < 10
    assert l5["cls"] == "L5" and abs(l5["centre"] - 300) < 10


def test_known_trojan_2005_tn53():
    state = orbit.state_from_elements(*TN53, EPOCH)
    R = dynamics.libration(EPOCH, dynamics.clones(state, 2), kyr=10, rtol=1e-9)
    assert R["summary"]["frac_L4"] == 1.0
    assert 50 < R["summary"]["centre_median"] < 70


def test_non_trojan_is_not_l4():
    R = dynamics.libration(EPOCH, [orbit.state_from_elements(44.0, 0.05, 2.0, 0.0, 0.0, 0.0, EPOCH)], kyr=5, rtol=1e-9)
    assert R["clones"][0]["cls"] == "escaped"


def test_planet_velocities_match_positions():
    X1, _ = dynamics.planets(EPOCH - 0.5)
    X2, _ = dynamics.planets(EPOCH + 0.5)
    _, W = dynamics.planets(EPOCH)
    err = np.linalg.norm((X2 - X1) - W, axis=1) / np.linalg.norm(W, axis=1)
    assert err[1:].max() < 1e-5             # astropy 'builtin' gives 1e-3..4e-3 here
