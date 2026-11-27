"""NSC rows from Mosaic3 / 90Prime get their own MPC station (catalog.sites), and the linker frame uses it (link.to_plane)."""
import numpy as np
from orbitsift import catalog, link, orbit


def _fake(monkeypatch):
    # one Mosaic3 exposure at (120, +32) from MJD 57000.1 for 100 s, one 90Prime at (150, +40) from 57000.2 for 200 s
    t = lambda s, ex, ra, de: (np.array([s]), np.array([ex / 86400]), np.radians([ra]), np.radians([de]))
    catalog._other_exposures.cache_clear()
    monkeypatch.setattr(catalog, "_other_exposures", lambda: {"k4m": t(57000.1, 100, 120, 32), "ksb": t(57000.2, 200, 150, 40)})


def test_sites(monkeypatch):
    _fake(monkeypatch)
    mjd = np.array([57000.1005, 57000.1005, 57000.2010, 57000.3, 57000.1005])
    ra = np.array([120.2, 125.0, 150.5, 150.5, 120.0])
    dec = np.array([32.1, 32.0, 40.3, 40.3, 32.6])
    # inside k4m; same time but 4 deg away (DECam elsewhere); inside ksb; after the ksb exposure; 0.6 deg off the k4m centre
    assert list(catalog.sites(mjd, ra, dec)) == ["695", "W84", "V00", "W84", "W84"]
    assert len(catalog.sites([], [], [])) == 0


def test_to_plane_per_row_site():
    mjd = np.array([57000.1, 57000.2])
    th, E = link.to_plane([120.0, 120.1], [32.0, 32.0], mjd, 120.0, 32.0, np.array(["W84", "695"]))
    _, E1 = link.to_plane([120.0], [32.0], mjd[:1], 120.0, 32.0, "W84")
    _, E2 = link.to_plane([120.1], [32.0], mjd[1:], 120.0, 32.0, "695")
    assert np.allclose(E[0], E1[0]) and np.allclose(E[1], E2[0])
    assert np.linalg.norm(orbit.observer(mjd[:1], "W84")[1] - orbit.observer(mjd[:1], "695")[1]) > 3e-5   # KP-CTIO > ~4500 km


def test_shipped_table_yx49():
    """The shipped table puts the NSC rows of 2014 YX49 (exposure names known from nsc_dr2.meas) on their stations."""
    catalog._other_exposures.cache_clear()
    mjd = [57399.365787, 57758.351146, 57751.268224, 57405.347156]
    ra, dec = [116.71819, 122.11162, 122.44048, 116.41432], [31.75679, 32.55243, 32.43502, 31.83257]
    assert list(catalog.sites(np.array(mjd) + 1e-5, ra, dec)) == ["V00", "695", "W84", "V00"]   # ksb, k4m, c4d, ksb
