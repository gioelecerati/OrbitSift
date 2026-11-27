import numpy as np
import pytest

from astropy.utils.data import is_url_in_cache

from orbitsift import dynamics, external, orbit

pytestmark = pytest.mark.skipif(not is_url_in_cache(external.DE440S),
                                reason="DE440s kernel not in the astropy cache (one-time 32 MB download, needs the network)")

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


def test_classify_resonant_circulating_and_scattering():
    """dynamics.classify on synthetic runs (250-yr samples over 3 Myr): a 3:2 angle librating about 180 deg, the same
    clone with the angle circulating, and a clone whose a wanders by 3 AU."""
    n = 12001
    t = np.arange(n) * 250.0
    lamN = (2 * np.pi * t / 164.8) % (2 * np.pi)
    a = np.full((n, 3), 39.4)
    a[:, 2] = 44.0 + 1.5 * np.sin(2 * np.pi * t / 2e6)
    phi = np.c_[np.pi + 1.2 * np.sin(2 * np.pi * t / 2e4), 2 * np.pi * t / 4e5, 2 * np.pi * t / 4e5]
    pom = np.zeros((n, 3))
    lam = (2 * lamN[:, None] + phi) / 3                       # phi = 3 lam - 2 lamN - pom
    run = dict(a=a, e=np.full((n, 3), 0.25), i=np.full((n, 3), 10.0), lam=lam, pom=pom, lamN=lamN, t_rm=np.full(3, np.nan), step_yr=250.0)
    labs = [c["lab"] for c in dynamics.classify(run)["clones"]]
    assert labs == ["resonant 3:2", "detached", "scattering"]


@pytest.mark.network                                          # the DE440s kernel (32 MB) is downloaded into the cache
def test_rebound_classes_pluto():
    """Pluto (system barycentre, JPL Horizons heliocentric ecliptic J2000 state at JD 2461000.5) and 10 near-identical
    clones over 2 Myr with the MERCURIUS setup: all 3:2 resonant under both the OSSOS and the DES rules."""
    pytest.importorskip("rebound")
    from orbitsift import external
    x = [19.11653073340727, -29.69358705886045, -2.350815879884498, 0.002719348165634998, 0.001001192583978724, -0.000895675837488105]
    r = external.rebound_classes_run(2461000.5, x, np.diag([1e-8] * 3 + [1e-10] * 3) ** 2, years=2e6, nclones=10)
    k = dynamics.classify(r)
    assert (k["cls"], k["agree"], k["des"], k["des_agree"]) == ("resonant 3:2", 1.0, "resonant 3:2", 1.0)
